"""Adapter for Irodori-TTS v5 (Japanese TTS, MIT licence), driven through its command line.

The engine lives in its own checkout and virtual environment. Only its documented
scripts are called, so its heavy dependencies stay out of this package and the engine
can be replaced without touching the rest of MyVoice.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import zipfile
from collections.abc import Callable, Sequence
from importlib.resources import as_file, files
from pathlib import Path

from .config import TrainingConfig
from .engine import EngineError, Guard, Measurement, Progress, TrainedArtifact, run_supervised
from .snapshot import SnapshotItem

# The adapter was written against these revisions; others may use different options.
SUPPORTED_COMMIT = "ee0d11b343646317a147f5ffc7afc01452ed309b"
BASE_REPO = "Aratako/Irodori-TTS-v5-Small"
BASE_REVISION = "041d283300abd513046421c706165700e0b2c1dd"
BASE_SIZE_BYTES = 4_747_968_826
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
# With the default path limit of Windows (260 characters), the loader of the engine fails
# once its cache folder has a longer path than this. Calculated, not tried on Windows.
WINDOWS_CACHE_PATH_LIMIT = 77
# Used only to measure results; (repository, revision).
SPEAKER_MODEL = ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e")
SPEECH_MODEL = ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d")

_TRAIN_LINE = re.compile(r"^step=(\d+) loss=([0-9.eE+-]+)")
_VALID_LINE = re.compile(r"^valid (?:final )?step=(\d+) loss=([0-9.eE+-]+)")
_CHECKPOINT_STEP = re.compile(r"^checkpoint_(?:best_val_loss_)?(\d+)(?:_[0-9.]+)?$")
_WATERMARK_WARNING = "will not be watermarked"

# Runs inside the engine environment. Everything needed later is cached here, because
# jobs that touch voice data run with network access to the model hub switched off.
_FETCH_SCRIPT = """
import sys
from huggingface_hub import hf_hub_download, snapshot_download
import silentcipher
root = snapshot_download(sys.argv[1], revision=sys.argv[2],
                         allow_patterns=["model.safetensors", "tokenizer/*"])
hf_hub_download(sys.argv[3], "weights.pth")
silentcipher.get_model(model_type="44.1k", device="cpu")
for name, revision in zip(sys.argv[4::2], sys.argv[5::2]):
    snapshot_download(name, revision=revision, allow_patterns=["*.json", "*.txt",
        "model.safetensors" if "whisper" in name else "pytorch_model.bin"])
print("MYVOICE_BASE=" + root)
"""


def parse_progress(line: str) -> Progress | None:
    for pattern, validation in ((_TRAIN_LINE, False), (_VALID_LINE, True)):
        if match := pattern.match(line.strip()):
            return Progress(int(match[1]), float(match[2]), validation)
    return None


def long_path_hint(cache: Path, *, windows: bool = os.name == "nt") -> str:
    """What to try when reading the recordings failed and the path limit may be the cause."""
    excess = len(str(cache)) - WINDOWS_CACHE_PATH_LIMIT
    if not windows or excess <= 0:
        return ""
    return (f"\nthe path of the data folder may be too long for Windows: "
            f"try a folder whose path is at least {excess} characters shorter (MYVOICE_HOME or --home)")


class IrodoriEngine:
    name = "irodori-tts-v5-small-lora"

    def __init__(self, engine_dir: str | Path, base_checkpoint: str | Path | None = None):
        self.engine_dir = Path(engine_dir).expanduser().resolve()
        self.base_checkpoint = Path(base_checkpoint).expanduser() if base_checkpoint else None

    @property
    def python(self) -> Path:
        windows = self.engine_dir / ".venv" / "Scripts" / "python.exe"
        return windows if windows.exists() else self.engine_dir / ".venv" / "bin" / "python"

    @staticmethod
    def _environment(*, offline: bool) -> dict[str, str]:
        env = {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled",
               "HF_HUB_DISABLE_TELEMETRY": "1"}
        if offline:
            env |= {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
        return env

    def version(self) -> str:
        try:
            result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.engine_dir,
                                    capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return "unknown"
        return result.stdout.strip() if result.returncode == 0 else "unknown"

    def problems(self) -> list[str]:
        found = []
        for script in ("prepare_manifest.py", "train.py", "infer.py",
                       "configs/train_v5_small_lora.yaml"):
            if not (self.engine_dir / script).is_file():
                found.append(f"engine file not found: {self.engine_dir / script}")
        if found:
            return found
        if (version := self.version()) != SUPPORTED_COMMIT:
            found.append(f"engine revision is {version}, expected {SUPPORTED_COMMIT}")
        if not self.python.exists():
            found.append(f"engine virtual environment not found: {self.engine_dir / '.venv'}")
        if self.base_checkpoint is None or not self.base_checkpoint.is_file():
            found.append("base model is not downloaded (run: myvoice engine fetch)")
        else:
            if self.base_checkpoint.stat().st_size != BASE_SIZE_BYTES:
                found.append(f"base model has an unexpected size: {self.base_checkpoint}")
            if not (self.base_checkpoint.parent / "tokenizer").is_dir():
                found.append(f"tokenizer directory is missing beside {self.base_checkpoint}")
        return found

    def audio_problem(self) -> str | None:
        """Whether the engine environment can decode audio; slow, so not part of ``problems``."""
        try:
            result = subprocess.run([str(self.python), "-c", "from torchcodec.decoders import AudioDecoder"],
                                    cwd=self.engine_dir, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"the engine environment could not be started: {exc}"
        if result.returncode == 0:
            return None
        lines = result.stderr.strip().splitlines()
        return f"the engine cannot decode audio (is FFmpeg installed and on PATH?): {lines[-1] if lines else ''}"

    def fetch(self, log_path: Path) -> Path:
        """Download the public base models. No voice data is involved."""
        root: list[str] = []

        def on_line(line: str) -> None:
            if line.startswith("MYVOICE_BASE="):
                root.append(line.removeprefix("MYVOICE_BASE="))

        run_supervised([str(self.python), "-c", _FETCH_SCRIPT, BASE_REPO, BASE_REVISION, CODEC_REPO,
                        *SPEAKER_MODEL, *SPEECH_MODEL],
                       cwd=self.engine_dir, env=self._environment(offline=False),
                       log_path=log_path, on_line=on_line)
        if not root:
            raise EngineError(f"the download did not report its location; log: {log_path}")
        self.base_checkpoint = Path(root[-1]) / "model.safetensors"
        return self.base_checkpoint

    def prepare(self, items: Sequence[SnapshotItem], work_dir: Path, config: TrainingConfig,
                guard: Guard) -> None:
        source = work_dir / "source.jsonl"
        manifest = work_dir / "manifest.jsonl"
        with source.open("w", encoding="utf-8", newline="\n") as stream:
            for item in items:
                stream.write(json.dumps({"audio": item.path, "text": item.transcript,
                                         "speaker": "owner"}, ensure_ascii=False) + "\n")
        # The loader repeats the whole cache path inside a file name. A short folder keeps
        # that below the path limit of Windows; it holds transcripts and does not outlive
        # this step.
        cache = work_dir.parent / "_c"
        shutil.rmtree(cache, ignore_errors=True)
        argv = [str(self.python), "prepare_manifest.py", "--dataset", "json",
                # A JSON list keeps paths that contain "=" or "," intact; the loader reads
                # each entry as a glob pattern, so "[" must be escaped.
                "--data-files", json.dumps([glob.escape(str(source))]), "--split", "train",
                "--audio-column", "audio", "--text-column", "text", "--speaker-column", "speaker",
                "--speaker-id-prefix", "myvoice",
                "--codec-repo", CODEC_REPO, "--output-manifest", str(manifest),
                "--latent-dir", str(work_dir / "latents"),
                "--cache-dir", str(cache), "--no-progress"]
        if config.device:
            argv += ["--device", config.device]
        try:
            run_supervised(argv, cwd=self.engine_dir, env=self._environment(offline=True),
                           log_path=work_dir / "prepare.log", guard=guard)
        except EngineError as exc:
            raise EngineError(f"{exc}{long_path_hint(cache)}") from exc
        finally:
            shutil.rmtree(cache, ignore_errors=True)
        written = sum(1 for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()) \
            if manifest.is_file() else 0
        if written != len(items):
            raise EngineError(f"the engine encoded {written} of {len(items)} recordings; "
                              f"see {work_dir / 'prepare.log'}")

    def _train_argv(self, work_dir: Path, config: TrainingConfig) -> list[str]:
        interval = str(max(1, config.max_steps // 10))
        argv = [str(self.python), "train.py", "--config", "configs/train_v5_small_lora.yaml",
                "--manifest", str(work_dir / "manifest.jsonl"),
                "--init-checkpoint", str(self.base_checkpoint),
                "--output-dir", str(work_dir / "checkpoints"),
                "--max-steps", str(config.max_steps),
                "--warmup-steps", str(max(1, config.max_steps // 20)),
                "--stable-steps", str(config.max_steps * 3 // 4),
                "--batch-size", str(config.batch_size),
                "--gradient-accumulation-steps", str(config.gradient_accumulation_steps),
                "--gradient-checkpointing", "--num-workers", "0",
                "--lr", str(config.learning_rate),
                "--lora-r", str(config.lora_rank), "--lora-alpha", str(config.lora_rank * 2),
                "--valid-ratio", "0.1", "--valid-every", interval, "--save-every", interval,
                "--checkpoint-best-n", "1", "--log-every", "10",
                "--seed", str(config.seed), "--no-progress", "--no-wandb"]
        if config.device:
            argv += ["--device", config.device]
        return argv

    def train(self, work_dir: Path, config: TrainingConfig, guard: Guard,
              on_progress: Callable[[Progress], None], *, resume: bool = False) -> TrainedArtifact:
        validation_loss: float | None = None

        def on_line(line: str) -> None:
            nonlocal validation_loss
            if progress := parse_progress(line):
                if progress.validation:
                    validation_loss = progress.loss
                on_progress(progress)

        argv = self._train_argv(work_dir, config)
        if resume:
            checkpoint = self._latest_checkpoint(work_dir / "checkpoints")
            if checkpoint is None:
                raise EngineError(f"no checkpoint to resume from in {work_dir}")
            argv += ["--resume", str(checkpoint)]
        run_supervised(argv, cwd=self.engine_dir,
                       env=self._environment(offline=True), log_path=work_dir / "train.log",
                       guard=guard, on_line=on_line)
        return TrainedArtifact(self._final_checkpoint(work_dir / "checkpoints"), validation_loss)

    def can_resume(self, work_dir: Path) -> bool:
        return self._latest_checkpoint(work_dir / "checkpoints") is not None

    @staticmethod
    def _latest_checkpoint(directory: Path) -> Path | None:
        """The newest complete checkpoint; one cut off while being written is skipped."""
        found = [(int(match[1]), path) for path in directory.glob("checkpoint_*")
                 if (match := _CHECKPOINT_STEP.match(path.name))
                 and (path / "adapter_model.safetensors").is_file()
                 # The trainer state is written last, as a zip whose index is at the end.
                 and zipfile.is_zipfile(path / "trainer_state.pt")]
        return max(found, default=(0, None))[1]

    @staticmethod
    def _final_checkpoint(directory: Path) -> Path:
        """The end of the schedule, where the learning rate has decayed.

        The checkpoint with the lowest validation loss is not used: with the few clips of a
        personal dataset that loss is dominated by the random noise of each pass.
        """
        path = directory / "checkpoint_final"
        if not (path / "adapter_model.safetensors").is_file():
            raise EngineError(f"training finished without a usable checkpoint in {directory}")
        return path

    def synthesize(self, text: str, *, references: Sequence[Path], adapter: Path | None,
                   output: Path, seed: int, device: str | None = None,
                   guard: Guard = lambda: None) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        argv = [str(self.python), "infer.py", "--checkpoint", str(self.base_checkpoint),
                # "--text=" keeps a text that starts with "-" from being read as an option.
                "--codec-repo", CODEC_REPO, f"--text={text}", "--output-wav", str(output),
                "--seed", str(seed), "--ref-wavs", *map(str, references)]
        if adapter is not None:
            argv += ["--lora-adapter", str(adapter)]
        if device:
            argv += ["--model-device", device, "--codec-device", device]
        unmarked: list[str] = []
        try:
            run_supervised(argv, cwd=self.engine_dir, env=self._environment(offline=True),
                           log_path=output.with_suffix(".log"), guard=guard,
                           on_line=lambda line: unmarked.append(line) if _WATERMARK_WARNING in line else None)
            guard()  # A withdrawal during the last seconds must not leave speech behind.
        except BaseException:
            output.unlink(missing_ok=True)  # No half-made speech stays behind.
            raise
        if unmarked:
            output.unlink(missing_ok=True)
            raise EngineError("the synthetic-speech watermark could not be embedded, so the audio was "
                              "discarded (run: myvoice engine fetch)")
        if not output.is_file():
            raise EngineError(f"the engine did not write {output}")

    def measure(self, clips: Sequence[tuple[Path, str]], *, real: Sequence[Path],
                work_dir: Path, guard: Guard = lambda: None) -> list[Measurement]:
        request, result = work_dir / "measure-request.json", work_dir / "measure-result.json"
        request.write_text(json.dumps({
            "real": [str(path) for path in real],
            "clips": [{"path": str(path), "text": text} for path, text in clips],
            "speaker_model": SPEAKER_MODEL, "speech_model": SPEECH_MODEL}, ensure_ascii=False),
            encoding="utf-8")
        with as_file(files("myvoice").joinpath("data/measure_speech.py")) as script:
            run_supervised([str(self.python), str(script), str(request), str(result)],
                           cwd=self.engine_dir, env=self._environment(offline=True),
                           log_path=work_dir / "measure.log", guard=guard)
        return [Measurement(**row) for row in json.loads(result.read_text(encoding="utf-8"))]
