"""Contract every training engine implements, and the supervised subprocess they share."""
from __future__ import annotations

import os
import queue
import subprocess
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from typing import Protocol

from .config import TrainingConfig
from .snapshot import SnapshotItem

GUARD_INTERVAL_SECONDS = 5.0


class EngineError(RuntimeError):
    """The engine is not usable or one of its processes failed."""


@dataclass(frozen=True, slots=True)
class Progress:
    step: int
    loss: float
    validation: bool = False


@dataclass(frozen=True, slots=True)
class TrainedArtifact:
    path: Path
    validation_loss: float | None


@dataclass(frozen=True, slots=True)
class Measurement:
    similarity: float  # Cosine to the real voice; higher is closer.
    cer: float  # Character error rate of a speech recognizer; lower is clearer.


Guard = Callable[[], None]  # Raises when the work must stop, e.g. consent was revoked.


class VoiceEngine(Protocol):
    name: str

    def version(self) -> str: ...
    def problems(self) -> list[str]: ...
    def prepare(self, items: Sequence[SnapshotItem], work_dir: Path, config: TrainingConfig,
                guard: Guard) -> None: ...
    def train(self, work_dir: Path, config: TrainingConfig, guard: Guard,
              on_progress: Callable[[Progress], None], *,
              resume: bool = False) -> TrainedArtifact: ...
    def can_resume(self, work_dir: Path) -> bool: ...
    def synthesize(self, text: str, *, references: Sequence[Path], adapter: Path | None,
                   output: Path, seed: int, device: str | None = None,
                   guard: Guard = lambda: None) -> None: ...
    def measure(self, clips: Sequence[tuple[Path, str]], *, real: Sequence[Path],
                work_dir: Path, guard: Guard = lambda: None) -> list[Measurement]: ...


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_supervised(argv: Sequence[str], *, cwd: Path, env: Mapping[str, str], log_path: Path,
                   guard: Guard = lambda: None, on_line: Callable[[str], None] = lambda line: None) -> None:
    """Run a process, append its output to ``log_path`` and call ``guard`` while it runs.

    The process is stopped when ``guard`` raises or the caller is interrupted, so no
    training continues in the background after consent is withdrawn.
    """
    guard()
    tail: deque[str] = deque(maxlen=15)
    lines: queue.Queue[str | None] = queue.Queue()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        process = subprocess.Popen(list(argv), cwd=cwd, env={**os.environ, **env},
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace")
    except OSError as exc:
        raise EngineError(f"could not start the engine: {exc}") from exc

    def read() -> None:
        for line in process.stdout:
            lines.put(line.rstrip("\n"))
        lines.put(None)

    reader = Thread(target=read, name="myvoice-engine-output", daemon=True)
    reader.start()
    next_guard = time.monotonic() + GUARD_INTERVAL_SECONDS
    try:
        with log_path.open("a", encoding="utf-8") as log:
            while True:
                try:
                    line = lines.get(timeout=0.5)
                except queue.Empty:
                    line = ""
                if line is None:
                    break
                if line:
                    log.write(line + "\n")
                    log.flush()
                    tail.append(line)
                    on_line(line)
                if time.monotonic() >= next_guard:
                    guard()
                    next_guard = time.monotonic() + GUARD_INTERVAL_SECONDS
        code = process.wait()
    finally:
        _stop(process)
        reader.join(timeout=5)
        process.stdout.close()
    if code != 0:
        output = "\n".join(tail)
        hint = ""
        if "out of memory" in output.lower():
            hint = " (GPU memory ran out: retry with a smaller --batch-size)"
        raise EngineError(f"engine process failed with exit code {code}{hint}; log: {log_path}\n{output}")
