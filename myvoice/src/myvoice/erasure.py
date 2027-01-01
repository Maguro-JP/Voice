"""Deletes recordings and everything derived from them once their consent is revoked."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .consent import ConsentError
from .dataset import DatasetAsset, DatasetRegistry
from .training.lock import exclusive_lock
from .training.snapshot import DatasetSnapshot
from .training.store import TrainingStore


@dataclass(frozen=True, slots=True)
class ErasurePlan:
    recordings: tuple[DatasetAsset, ...]  # Recorded by MyVoice: file and metadata are deleted.
    external: tuple[DatasetAsset, ...]  # Imported: only metadata; the original file is the user's.
    run_ids: tuple[str, ...]
    unregistered: tuple[Path, ...]  # Left in the recordings folder by a crash while recording.

    @property
    def empty(self) -> bool:
        return not (self.recordings or self.external or self.run_ids or self.unregistered)


class DataEraser:
    def __init__(self, *, registry: DatasetRegistry, store: TrainingStore, recordings_dir: Path,
                 runs_dir: Path):
        self.registry = registry
        self.store = store
        self.recordings_dir = recordings_dir.resolve()
        self.runs_dir = runs_dir.resolve()

    def _revoked(self, grant_id: str) -> bool:
        try:
            self.registry.ledger.get_active(grant_id)
        except ConsentError:
            return True
        return False

    def plan(self) -> ErasurePlan:
        """List what belongs to revoked consents. Data under an active consent is never listed."""
        assets = [a for a in self.registry.list_assets() if self._revoked(a.consent_grant_id)]
        internal = [a for a in assets if Path(a.local_path).is_relative_to(self.recordings_dir)]
        run_ids = []
        for run in self.store.runs():
            path = self.runs_dir / run.run_id / "snapshot.json"
            if path.is_file() and any(map(self._revoked, DatasetSnapshot.load(path).grant_ids)):
                run_ids.append(run.run_id)
        registered = {Path(a.local_path) for a in self.registry.list_assets()}
        unregistered = [p for p in sorted(self.recordings_dir.glob("*.wav")) if p not in registered]
        return ErasurePlan(tuple(internal), tuple(a for a in assets if a not in internal),
                           tuple(run_ids), tuple(unregistered))

    def erase(self, plan: ErasurePlan) -> None:
        """Delete files first and records second, so a failure can simply be retried."""
        with exclusive_lock(self.runs_dir / "training.lock"):
            for run_id in plan.run_ids:
                directory = self.runs_dir / run_id
                # The snapshot marks the run as erasable and therefore goes last.
                for entry in directory.iterdir():
                    if entry.name == "snapshot.json":
                        continue
                    shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
                self.store.erase_run(run_id)
                shutil.rmtree(directory)
            for asset in plan.recordings:
                Path(asset.local_path).unlink(missing_ok=True)
                self.registry.forget(asset.asset_id)
            for path in plan.unregistered:
                path.unlink(missing_ok=True)
            for asset in plan.external:
                self.registry.forget(asset.asset_id)
