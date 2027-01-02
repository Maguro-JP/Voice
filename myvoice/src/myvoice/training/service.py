"""Training workflow: snapshot, train, compare by ear, promote, speak."""
from __future__ import annotations

import random
import shutil
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..consent import ConsentError, ConsentScope
from ..dataset import DatasetRegistry, ReviewStatus, verify_asset_audio
from .config import TrainingConfig
from .engine import EngineError, Measurement, Progress, VoiceEngine
from .lock import exclusive_lock
from .snapshot import DatasetNotReady, DatasetSnapshot, build_snapshot, select_recordings
from .store import (ModelStatus, PromotionBlocked, RunStatus, TrainingRun, TrainingStore, VoiceModel,
                    Vote)

# Around this length, more reference audio brings little extra speaker similarity
# according to the benchmark in the model card of the base model.
REFERENCE_SECONDS = 60.0
MAX_COMPARISON_PAIRS = 5
MAX_REAL_RECORDINGS = 10


class ModelDataMissing(FileNotFoundError):
    """The run folder of a model is gone, so the model can neither speak nor be compared."""

    def __init__(self, model_id: str, directory: Path):
        super().__init__(f"the training data of {model_id} no longer exists: {directory}")
        self.directory = directory


class RecordingsMissing(ValueError):
    """A model exists, but no recording it could imitate: all were moved, edited or removed."""

    def __init__(self, model_id: str):
        super().__init__(f"none of the recordings {model_id} was trained on can be read any more")
        self.model_id = model_id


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
                                 resume=self.has_checkpoint(run_id))

    def stopped_run(self, subject_id: str) -> TrainingRun | None:
        """The latest run, if it stopped early and its data was not deleted."""
        runs = [run for run in self.store.runs() if run.subject_id == subject_id]
        if not runs or runs[-1].status is RunStatus.SUCCEEDED:
            return None
        return runs[-1] if (self.runs_dir / runs[-1].run_id / "snapshot.json").is_file() else None

    def has_checkpoint(self, run_id: str) -> bool:
        """Whether a run got far enough to be continued instead of starting from step 0."""
        return self.engine.can_resume(self.runs_dir / run_id)

    def unfinished_run(self, subject_id: str) -> str | None:
        """The stopped run, if a new run would learn from the same recordings."""
        run = self.stopped_run(subject_id)
        if run is None:
            return None
        try:
            snapshot = DatasetSnapshot.load(self.runs_dir / run.run_id / "snapshot.json")
        except ValueError:  # Cut off by a crash: that run cannot continue, a new one can start.
            return None
        return run.run_id if self._is_current_data(snapshot) else None

    def resumable_run(self, subject_id: str, config: TrainingConfig) -> str | None:
        """The unfinished run, if it can continue: same settings and same engine version."""
        run_id = self.unfinished_run(subject_id)
        if run_id is None:
            return None
        run = self.store.run(run_id)
        if run.config != config.to_dict() or \
                (run.engine, run.engine_version) != (self.engine.name, self.engine.version()):
            return None
        return run_id

    def _is_current_data(self, snapshot: DatasetSnapshot) -> bool:
        try:
            now = build_snapshot(self.registry, subject_id=snapshot.subject_id)
        except DatasetNotReady:
            return False
        return (now.training, now.held_out) == (snapshot.training, snapshot.held_out)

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
                # Recordings may have been moved since the run began.
                items = [replace(item, path=self.registry.get(item.asset_id).local_path)
                         for item in snapshot.training]
                self.engine.prepare(items, work_dir, config, guard)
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
        path = self.runs_dir / model.run_id / "snapshot.json"
        if not path.is_file():
            raise ModelDataMissing(model.model_id, path.parent)
        return DatasetSnapshot.load(path)

    def require_consent(self, model: VoiceModel) -> None:
        """Raise unless every consent behind the model is still in force."""
        self._require_consent(self.snapshot_of(model))

    def current_model(self, subject_id: str) -> VoiceModel | None:
        """The voice in use. A promoted model whose consent is gone does not count."""
        promoted = self.store.promoted(subject_id)
        if promoted is None:
            return None
        try:
            self._require_consent(self.snapshot_of(promoted))
        except (ConsentError, FileNotFoundError):
            return None
        return promoted

    def _trained_models(self, subject_id: str) -> list[VoiceModel]:
        """Models whose run folder is still there. Without it, a model can neither speak nor be compared."""
        return [model for model in self.store.models()
                if model.subject_id == subject_id and model.status is not ModelStatus.DELETED
                and (self.runs_dir / model.run_id / "snapshot.json").is_file()]

    def latest_candidate(self, subject_id: str) -> VoiceModel | None:
        """The newest model, if it is still waiting for a decision."""
        models = self._trained_models(subject_id)
        return models[-1] if models and models[-1].status is ModelStatus.CANDIDATE else None

    def base_candidate(self, subject_id: str) -> VoiceModel | None:
        """The newest model, if it can become the first voice without training again.

        It must have learned from the current recordings, and no finished comparison may
        have gone against it.
        """
        model = self.latest_candidate(subject_id)
        if model is None or not self._is_current_data(self.snapshot_of(model)):
            return None
        votes = [pair.vote for pair in self.store.pairs(model.model_id)]
        if votes and None not in votes and votes.count(Vote.TRAINED) <= votes.count(Vote.BASELINE):
            return None
        return model

    def _since_latest_model(self, subject_id: str) -> tuple[set, set]:
        """The recordings a run would use now, and those the latest model was trained with."""
        def content(snapshot: DatasetSnapshot) -> set:
            return {(i.asset_id, i.sha256, i.transcript, i.duration_seconds)
                    for i in snapshot.training + snapshot.held_out}

        models = self._trained_models(subject_id)
        before = content(self.snapshot_of(models[-1])) if models else set()
        return content(select_recordings(self.registry, subject_id=subject_id)), before

    def data_changed(self, subject_id: str) -> bool:
        """Whether a new run would learn from other recordings or texts than the latest model."""
        now, before = self._since_latest_model(subject_id)
        return now != before

    def untrained_seconds(self, subject_id: str) -> float:
        """Length of the usable recordings that were added after the latest model was trained."""
        now, before = self._since_latest_model(subject_id)
        known = {(asset_id, digest) for asset_id, digest, _, _ in before}
        return sum(seconds for asset_id, digest, _, seconds in now if (asset_id, digest) not in known)

    def _references(self, snapshot: DatasetSnapshot) -> list[Path]:
        """About a minute of the recordings a model was trained on, for the engine to imitate.

        Recordings that were moved, edited or removed since are skipped, so that one lost
        file does not silence the model.
        """
        paths, seconds = [], 0.0
        for item in snapshot.training:
            try:
                asset = self.registry.get(item.asset_id)
                verify_asset_audio(asset)
            except (KeyError, FileNotFoundError, ValueError):
                continue
            if asset.sha256 != item.sha256:
                continue
            paths.append(Path(asset.local_path))
            seconds += item.duration_seconds
            if seconds >= REFERENCE_SECONDS:
                break
        return paths

    def _baseline(self, subject_id: str) -> tuple[VoiceModel | None, list[Path]]:
        """The voice in use with its reference recordings, or (None, []) if none can speak."""
        current = self.current_model(subject_id)
        references = self._references(self.snapshot_of(current)) if current else []
        return (current, references) if references else (None, [])

    def voice_in_use(self, subject_id: str) -> VoiceModel | None:
        """The voice in use, if it can speak. ``current_model`` also names one that lost its recordings."""
        return self._baseline(subject_id)[0]

    def baseline_name(self, subject_id: str) -> str:
        """What a candidate has to win against now, as comparisons record it."""
        current = self.voice_in_use(subject_id)
        return current.model_id if current else "untrained"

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
        references = self._references(snapshot)
        if not references:
            raise RecordingsMissing(model.model_id)
        self.engine.synthesize(text, references=references, adapter=Path(model.adapter_path),
                               output=output, seed=seed, device=device,
                               guard=lambda: self._require_consent(snapshot))

    def compare(self, model_id: str, *, device: str | None = None,
                on_pair: Callable[[int, int], None] = lambda done, total: None) -> None:
        """Synthesize held-out sentences with the model and with its baseline.

        The baseline is the voice in use, or the untrained engine imitating the same
        reference recordings when there is none. Both use the same seed. The lock keeps a
        deletion from running in between.
        """
        with exclusive_lock(self.runs_dir / "training.lock"):
            model = self.store.model(model_id)
            snapshot = self.snapshot_of(model)
            self._require_consent(snapshot)
            self._require_engine()
            if model.status is ModelStatus.PROMOTED:
                raise ValueError("the model is already promoted")
            references = self._references(snapshot)
            if not references:
                raise RecordingsMissing(model.model_id)
            promoted, baseline_references = self._baseline(model.subject_id)
            baseline_snapshot = self.snapshot_of(promoted) if promoted else None

            def guard() -> None:
                # A model without consent must not speak, not even as a baseline.
                self._require_consent(snapshot)
                if baseline_snapshot is not None:
                    self._require_consent(baseline_snapshot)

            directory = self.runs_dir / model.run_id / f"comparison-{uuid4().hex[:6]}"
            texts = sorted({item.transcript for item in snapshot.held_out})[:MAX_COMPARISON_PAIRS]
            pairs = []
            try:
                for index, text in enumerate(texts, start=1):
                    trained_is_a = random.random() < 0.5
                    first, second = directory / f"{index:02d}-a.wav", directory / f"{index:02d}-b.wav"
                    trained, baseline = (first, second) if trained_is_a else (second, first)
                    self.engine.synthesize(text, references=references, adapter=Path(model.adapter_path),
                                           output=trained, seed=index, device=device, guard=guard)
                    self.engine.synthesize(text, references=baseline_references or references,
                                           adapter=Path(promoted.adapter_path) if promoted else None,
                                           output=baseline, seed=index, device=device, guard=guard)
                    pairs.append((promoted.model_id if promoted else "untrained", text, trained,
                                  baseline, trained_is_a))
                    on_pair(index, len(texts))
                guard()
            except BaseException:
                # Speech made up to a withdrawal must not stay, and an unfinished set is of no use.
                shutil.rmtree(directory, ignore_errors=True)
                raise
            self.store.replace_pairs(model_id, pairs)
            for earlier in (self.runs_dir / model.run_id).glob("comparison-*"):
                if earlier != directory:  # Audio of a comparison that no pair refers to any more.
                    shutil.rmtree(earlier, ignore_errors=True)

    def measure(self, model_id: str) -> dict[str, Measurement]:
        """Measure the comparison clips against held-out recordings of the real voice.

        The numbers inform the owner and do not decide promotion: no pass mark has been
        established yet. The real recordings show what a perfect result would score.
        """
        with exclusive_lock(self.runs_dir / "training.lock"):
            pairs = self.store.pairs(model_id)
            if not pairs:
                raise ValueError("create a comparison first")
            snapshot = self.snapshot_of(self.store.model(model_id))
            self._require_consent(snapshot)
            self._require_engine()
            real = []
            for item in snapshot.held_out:
                try:
                    asset = self.registry.get(item.asset_id)
                    verify_asset_audio(asset)
                except (KeyError, FileNotFoundError, ValueError):
                    continue
                if asset.sha256 == item.sha256 and len(real) < MAX_REAL_RECORDINGS:
                    real.append((Path(asset.local_path), item.transcript))
            if len(real) < 2:
                raise ValueError("fewer than two held-out recordings are left to measure against")
            clips = [("real", path, text) for path, text in real]
            clips += [("trained", Path(pair.trained_path), pair.text) for pair in pairs]
            clips += [("baseline", Path(pair.baseline_path), pair.text) for pair in pairs]

            def guard() -> None:
                self._require_consent(snapshot)

            results = self.engine.measure([(path, text) for _, path, text in clips],
                                          real=[path for path, _ in real],
                                          work_dir=Path(pairs[0].trained_path).parent, guard=guard)
            guard()
            averages = {}
            for source in ("real", "baseline", "trained"):
                rows = [r for (name, _, _), r in zip(clips, results, strict=True) if name == source]
                averages[source] = Measurement(sum(r.similarity for r in rows) / len(rows),
                                               sum(r.cer for r in rows) / len(rows))
            self.store.save_measurements(model_id, averages)
            return averages

    def promote(self, model_id: str) -> VoiceModel:
        """Switch to a model that won its comparison with the voice in use, or back to an earlier one."""
        model = self.store.model(model_id)
        self._require_consent(self.snapshot_of(model))
        return self.store.promote(model_id, baseline=self.baseline_name(model.subject_id))

    def adopt_base(self, model_id: str) -> VoiceModel:
        """Make the first model the voice in use.

        Nothing exists yet that it could be compared with. Every later model has to win a
        blind comparison with the voice in use.
        """
        model = self.store.model(model_id)
        self._require_consent(self.snapshot_of(model))
        if self.voice_in_use(model.subject_id) is not None:
            raise PromotionBlocked("a voice is already in use; a new model must win a comparison with it")
        return self.store.promote(model_id, first=True)
