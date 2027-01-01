"""Training workflow: snapshot, train, compare by ear, promote, speak."""
from __future__ import annotations

import random
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..consent import ConsentError, ConsentScope
from ..dataset import DatasetRegistry, ReviewStatus, verify_asset_audio
from .config import TrainingConfig
from .engine import EngineError, Measurement, Progress, VoiceEngine
from .lock import exclusive_lock
from .snapshot import DatasetSnapshot, build_snapshot
from .store import RunStatus, TrainingStore, VoiceModel

# Around this length, more reference audio brings little extra speaker similarity
# according to the benchmark in the model card of the base model.
REFERENCE_SECONDS = 60.0
MAX_COMPARISON_PAIRS = 5
MAX_REAL_RECORDINGS = 10


class TrainingService:
    def __init__(self, *, registry: DatasetRegistry, store: TrainingStore, engine: VoiceEngine,
                 runs_dir: str | Path):
        self.registry = registry
        self.store = store
        self.engine = engine
        self.runs_dir = Path(runs_dir).expanduser().resolve()

    def _require_engine(self) -> None:
        if problems := self.engine.problems():
            raise EngineError("the training engine is not ready:\n- " + "\n- ".join(problems))

    def _require_consent(self, snapshot: DatasetSnapshot) -> None:
        for grant_id in snapshot.grant_ids:
            grant = self.registry.ledger.require(grant_id, ConsentScope.BASE_VOICE_TRAINING)
            if grant.subject_id != snapshot.subject_id:
                raise ConsentError("consent subject does not match the training data")

    def train(self, *, subject_id: str, config: TrainingConfig,
              on_progress: Callable[[Progress], None] = lambda progress: None,
              on_snapshot: Callable[[DatasetSnapshot], None] = lambda snapshot: None) -> VoiceModel:
        """Train on the currently approved recordings and register a candidate model."""
        self._require_engine()
        with exclusive_lock(self.runs_dir / "training.lock"):
            self.store.close_stale_runs()
            snapshot = build_snapshot(self.registry, subject_id=subject_id)
            on_snapshot(snapshot)
            run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:6]}"
            work_dir = self.runs_dir / run_id
            work_dir.mkdir(parents=True)
            snapshot.save(work_dir / "snapshot.json")
            self.store.start_run(run_id=run_id, subject_id=subject_id, engine=self.engine.name,
                                 engine_version=self.engine.version(), config=config.to_dict())
            return self._execute(run_id, snapshot, config, on_progress, resume=False)

    def resume(self, run_id: str, *,
               on_progress: Callable[[Progress], None] = lambda progress: None) -> VoiceModel:
        """Continue a stopped run from its last checkpoint, with its own data and settings."""
        self._require_engine()
        with exclusive_lock(self.runs_dir / "training.lock"):
            self.store.close_stale_runs()
            run = self.store.run(run_id)
            if run.status is RunStatus.SUCCEEDED:
                raise ValueError("the run is already complete")
            if (run.engine, run.engine_version) != (self.engine.name, self.engine.version()):
                raise ValueError("the run was started with another engine version; start a new run")
            path = self.runs_dir / run_id / "snapshot.json"
            if not path.is_file():
                raise ValueError("the data of this run no longer exists; start a new run")
            snapshot = DatasetSnapshot.load(path)
            self._require_consent(snapshot)
            self._require_unchanged(snapshot)
            self.store.reopen_run(run_id)
            return self._execute(run_id, snapshot, TrainingConfig(**run.config), on_progress,
                                 resume=self.engine.can_resume(self.runs_dir / run_id))

    def _require_unchanged(self, snapshot: DatasetSnapshot) -> None:
        for item in snapshot.training:
            try:
                asset = self.registry.get(item.asset_id)
            except KeyError:
                asset = None
            if asset is None or asset.review_status is not ReviewStatus.APPROVED or \
                    (asset.transcript, asset.sha256) != (item.transcript, item.sha256):
                raise ValueError(f"recording {item.asset_id} changed after the run started; start a new run")
            verify_asset_audio(asset)

    def _execute(self, run_id: str, snapshot: DatasetSnapshot, config: TrainingConfig,
                 on_progress: Callable[[Progress], None], *, resume: bool) -> VoiceModel:
        work_dir = self.runs_dir / run_id

        def guard() -> None:
            self._require_consent(snapshot)

        try:
            if not resume:
                self.engine.prepare(snapshot.training, work_dir, config, guard)
            artifact = self.engine.train(work_dir, config, guard, on_progress, resume=resume)
            guard()  # Consent may have been withdrawn during the last steps.
            return self.store.add_model(model_id=f"voice-{run_id}", run_id=run_id,
                                        subject_id=snapshot.subject_id, engine=self.engine.name,
                                        adapter_path=artifact.path,
                                        validation_loss=artifact.validation_loss)
        except KeyboardInterrupt:
            self.store.finish_run(run_id, RunStatus.CANCELLED, "stopped by the user")
            raise
        except ConsentError as exc:
            self.store.finish_run(run_id, RunStatus.CANCELLED, f"consent: {exc}")
            raise
        except Exception as exc:
            self.store.finish_run(run_id, RunStatus.FAILED, str(exc))
            raise

    def snapshot_of(self, model: VoiceModel) -> DatasetSnapshot:
        return DatasetSnapshot.load(self.runs_dir / model.run_id / "snapshot.json")

    def _references(self, snapshot: DatasetSnapshot) -> list[Path]:
        paths, seconds = [], 0.0
        for item in snapshot.training:
            verify_asset_audio(self.registry.get(item.asset_id))
            paths.append(Path(item.path))
            seconds += item.duration_seconds
            if seconds >= REFERENCE_SECONDS:
                break
        return paths

    def speak(self, model: VoiceModel, text: str, output: Path, *, seed: int = 0,
              device: str | None = None) -> None:
        """Synthesize with a model, provided every consent behind it is still active."""
        if not text.strip():
            raise ValueError("text must not be empty")
        if output.exists():
            raise FileExistsError(output)
        snapshot = self.snapshot_of(model)
        self._require_consent(snapshot)
        self._require_engine()
        self.engine.synthesize(text, references=self._references(snapshot),
                               adapter=Path(model.adapter_path), output=output, seed=seed,
                               device=device)

    def compare(self, model_id: str, *, device: str | None = None,
                on_pair: Callable[[int, int], None] = lambda done, total: None) -> None:
        """Synthesize held-out sentences with the model and with its baseline.

        The baseline is the promoted model, or the untrained engine imitating the same
        reference recordings when nothing is promoted yet. Both use the same seed.
        """
        model = self.store.model(model_id)
        snapshot = self.snapshot_of(model)
        self._require_consent(snapshot)
        self._require_engine()
        promoted = self.store.promoted(model.subject_id)
        if promoted is not None and promoted.model_id == model_id:
            raise ValueError("the model is already promoted")
        references = self._references(snapshot)
        baseline_references = references
        if promoted is not None:
            promoted_snapshot = self.snapshot_of(promoted)
            try:
                self._require_consent(promoted_snapshot)
            except ConsentError:
                promoted = None  # A model without consent must not speak, not even as a baseline.
            else:
                baseline_references = self._references(promoted_snapshot)
        directory = self.runs_dir / model.run_id / f"comparison-{uuid4().hex[:6]}"
        texts = sorted({item.transcript for item in snapshot.held_out})[:MAX_COMPARISON_PAIRS]
        pairs = []
        for index, text in enumerate(texts, start=1):
            trained_is_a = random.random() < 0.5
            first, second = directory / f"{index:02d}-a.wav", directory / f"{index:02d}-b.wav"
            trained, baseline = (first, second) if trained_is_a else (second, first)
            self.engine.synthesize(text, references=references, adapter=Path(model.adapter_path),
                                   output=trained, seed=index, device=device)
            self.engine.synthesize(text, references=baseline_references,
                                   adapter=Path(promoted.adapter_path) if promoted else None,
                                   output=baseline, seed=index, device=device)
            pairs.append((promoted.model_id if promoted else "untrained", text, trained, baseline,
                          trained_is_a))
            on_pair(index, len(texts))
        self.store.replace_pairs(model_id, pairs)

    def measure(self, model_id: str) -> dict[str, Measurement]:
        """Measure the comparison clips against held-out recordings of the real voice.

        The numbers inform the owner and do not decide promotion: no pass mark has been
        established yet. The real recordings show what a perfect result would score.
        """
        pairs = self.store.pairs(model_id)
        if not pairs:
            raise ValueError("create a comparison first")
        snapshot = self.snapshot_of(self.store.model(model_id))
        self._require_consent(snapshot)
        self._require_engine()
        real = snapshot.held_out[:MAX_REAL_RECORDINGS]
        for item in real:
            verify_asset_audio(self.registry.get(item.asset_id))
        clips = [("real", Path(item.path), item.transcript) for item in real]
        clips += [("trained", Path(pair.trained_path), pair.text) for pair in pairs]
        clips += [("baseline", Path(pair.baseline_path), pair.text) for pair in pairs]
        results = self.engine.measure([(path, text) for _, path, text in clips],
                                      real=[Path(item.path) for item in real],
                                      work_dir=Path(pairs[0].trained_path).parent)
        averages = {}
        for source in ("real", "baseline", "trained"):
            rows = [r for (name, _, _), r in zip(clips, results, strict=True) if name == source]
            averages[source] = Measurement(sum(r.similarity for r in rows) / len(rows),
                                           sum(r.cer for r in rows) / len(rows))
        self.store.save_measurements(model_id, averages)
        return averages

    def promote(self, model_id: str) -> VoiceModel:
        self._require_consent(self.snapshot_of(self.store.model(model_id)))
        return self.store.promote(model_id)
