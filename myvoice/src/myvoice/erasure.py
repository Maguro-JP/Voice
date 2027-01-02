"""Deletes recordings and everything derived from them once their consent is revoked."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .consent import ConsentError
from .dataset import DatasetAsset, DatasetRegistry, digest_file
from .training.lock import exclusive_lock
from .training.snapshot import DatasetSnapshot
from .training.store import TrainingStore


@dataclass(frozen=True, slots=True)
class ErasurePlan:
    recordings: tuple[DatasetAsset, ...]  # Recorded by MyVoice: file and metadata are deleted.
    external: tuple[DatasetAsset, ...]  # Only metadata: the file is the user's own or still in use.
    run_ids: tuple[str, ...]
    unregistered: tuple[Path, ...]  # Left in the recordings folder by a crash while recording.

    @property
    def empty(self) -> bool:
        return not (self.recordings or self.external or self.run_ids or self.unregistered)

    @property
    def targets(self) -> tuple[frozenset, ...]:
        """What is deleted, by name. A recording whose review changed meanwhile is the same target."""
        return (frozenset(asset.asset_id for asset in self.recordings),
                frozenset(asset.asset_id for asset in self.external),
                frozenset(self.run_ids), frozenset(self.unregistered))


class DataEraser:
    def __init__(self, *, registry: DatasetRegistry, store: TrainingStore, recordings_dir: Path,
                 runs_dir: Path, recording_lock: Path):
        self.registry = registry
        self.store = store
        self.recordings_dir = recordings_dir.resolve()
        self.runs_dir = runs_dir.resolve()
        self.recording_lock = recording_lock

    def _revoked(self, grant_id: str) -> bool:
        try:
            self.registry.ledger.get_active(grant_id)
        except ConsentError:
            return True
        return False

    def plan(self) -> ErasurePlan:
        """List what belongs to revoked consents. Data under an active consent is never listed."""
        assets = self.registry.list_assets()
        revoked_grants = {g for g in {a.consent_grant_id for a in assets} if self._revoked(g)}
        revoked = [a for a in assets if a.consent_grant_id in revoked_grants]
        # A file that was registered again under an active consent is still needed.
        in_use = {Path(a.local_path) for a in assets if a.consent_grant_id not in revoked_grants}
        internal = [a for a in revoked if Path(a.local_path).is_relative_to(self.recordings_dir)
                    and Path(a.local_path) not in in_use]
        run_ids = []
        for run in self.store.runs():
            path = self.runs_dir / run.run_id / "snapshot.json"
            if path.is_file() and any(map(self._revoked, DatasetSnapshot.load(path).grant_ids)):
                run_ids.append(run.run_id)
        unregistered = [path for path in sorted(self.recordings_dir.glob("*.wav"))
                        if not any(self._is_registered_as(path, asset) for asset in assets)]
        return ErasurePlan(tuple(internal), tuple(a for a in revoked if a not in internal),
                           tuple(run_ids), tuple(unregistered))

    @staticmethod
    def _is_registered_as(path: Path, asset: DatasetAsset) -> bool:
        """Whether a file may be the audio of a registered recording, and so is no leftover.

        Registered paths are absolute and go stale when the data folder is moved, so the
        name alone counts while the registered place is empty. If the recording is found
        elsewhere, a file of the same name here has to hold the same audio.
        """
        known = Path(asset.local_path)
        return known.name == path.name and (
            known == path or not known.is_file() or digest_file(path) == asset.sha256)

    def erase(self, confirmed: ErasurePlan) -> ErasurePlan:
        """Delete what the user confirmed and what is still deletable now; returns what was deleted.

        Files go first and records second, so a failure can simply be retried.
        """
        with exclusive_lock(self.runs_dir / "training.lock"), exclusive_lock(self.recording_lock):
            now = self.plan()
            # A file goes only if its deletion was confirmed and is still due. A recording
            # shown as "metadata only" keeps its file even if that file could go by now.
            with_file = {asset.asset_id for asset in confirmed.recordings}
            record_only = {asset.asset_id for asset in confirmed.external}
            revoked = now.recordings + now.external
            recordings = tuple(a for a in now.recordings if a.asset_id in with_file)
            plan = ErasurePlan(recordings,
                               tuple(a for a in revoked if a.asset_id in with_file | record_only
                                     and a not in recordings),
                               tuple(r for r in now.run_ids if r in confirmed.run_ids),
                               tuple(p for p in now.unregistered if p in confirmed.unregistered))
            for run_id in plan.run_ids:
                directory = self.runs_dir / run_id
                # The snapshot marks the run as erasable and therefore goes last.
                for entry in directory.iterdir():
                    if entry.name == "snapshot.json":
                        continue
                    shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
                self.store.erase_run(run_id)
                shutil.rmtree(directory)
            shutil.rmtree(self.runs_dir / "_c", ignore_errors=True)  # Scratch of an interrupted run.
            for asset in plan.recordings:
                Path(asset.local_path).unlink(missing_ok=True)
                self.registry.forget(asset.asset_id)
            for path in plan.unregistered:
                path.unlink(missing_ok=True)
            for asset in plan.external:
                self.registry.forget(asset.asset_id)
            return plan
