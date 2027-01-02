"""Persistent registry of training runs, model versions and listening comparisons."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path

from .engine import Measurement


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"  # The process ended without recording a result.


class ModelStatus(StrEnum):
    CANDIDATE = "candidate"
    PROMOTED = "promoted"
    RETIRED = "retired"
    DELETED = "deleted"  # Files were erased; the row remains as a record.


class Vote(StrEnum):
    TRAINED = "trained"
    BASELINE = "baseline"
    SAME = "same"


@dataclass(frozen=True, slots=True)
class TrainingRun:
    run_id: str
    subject_id: str
    status: RunStatus
    engine: str
    engine_version: str
    config: dict
    started_at: str
    finished_at: str | None
    detail: str | None


@dataclass(frozen=True, slots=True)
class VoiceModel:
    model_id: str
    run_id: str
    subject_id: str
    engine: str
    adapter_path: str
    validation_loss: float | None
    status: ModelStatus
    created_at: str


@dataclass(frozen=True, slots=True)
class ComparisonPair:
    pair_id: int
    model_id: str
    baseline: str
    text: str
    trained_path: str
    baseline_path: str
    trained_is_a: bool
    vote: Vote | None


class PromotionBlocked(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrainingStore:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS training_runs (
                run_id TEXT PRIMARY KEY, subject_id TEXT NOT NULL, status TEXT NOT NULL,
                engine TEXT NOT NULL, engine_version TEXT NOT NULL, config_json TEXT NOT NULL,
                started_at TEXT NOT NULL, finished_at TEXT, detail TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS voice_models (
                model_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES training_runs(run_id),
                subject_id TEXT NOT NULL, engine TEXT NOT NULL, adapter_path TEXT NOT NULL,
                validation_loss REAL, status TEXT NOT NULL, created_at TEXT NOT NULL)""")
            db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_promoted_model
                ON voice_models(subject_id) WHERE status = 'promoted'""")
            db.execute("""CREATE TABLE IF NOT EXISTS model_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL REFERENCES voice_models(model_id),
                status TEXT NOT NULL, occurred_at TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS comparison_pairs (
                pair_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL REFERENCES voice_models(model_id),
                baseline TEXT NOT NULL, text TEXT NOT NULL, trained_path TEXT NOT NULL,
                baseline_path TEXT NOT NULL, trained_is_a INTEGER NOT NULL, vote TEXT)""")

        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS model_measurements (
                model_id TEXT NOT NULL REFERENCES voice_models(model_id),
                source TEXT NOT NULL CHECK(source IN ('real','baseline','trained')),
                similarity REAL NOT NULL, cer REAL NOT NULL, PRIMARY KEY (model_id, source))""")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")  # Overwrite deleted text in the file.
        return db

    # Runs

    def start_run(self, *, run_id: str, subject_id: str, engine: str, engine_version: str,
                  config: dict) -> None:
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO training_runs VALUES (?,?,?,?,?,?,?,NULL,NULL)",
                       (run_id, subject_id, RunStatus.RUNNING, engine, engine_version,
                        json.dumps(config), _now()))

    def finish_run(self, run_id: str, status: RunStatus, detail: str | None = None) -> None:
        with closing(self._connect()) as db, db:
            db.execute("UPDATE training_runs SET status=?, finished_at=?, detail=? WHERE run_id=?",
                       (status, _now(), detail, run_id))

    def close_stale_runs(self) -> None:
        """Mark runs left behind by a crash. Call only while holding the training lock."""
        with closing(self._connect()) as db, db:
            db.execute("UPDATE training_runs SET status=?, finished_at=? WHERE status=?",
                       (RunStatus.INTERRUPTED, _now(), RunStatus.RUNNING))

    def reopen_run(self, run_id: str) -> None:
        """Mark a stopped run as running again. It becomes the latest run."""
        with closing(self._connect()) as db, db:
            db.execute("UPDATE training_runs SET status=?, started_at=?, finished_at=NULL, detail=NULL "
                       "WHERE run_id=?", (RunStatus.RUNNING, _now(), run_id))

    def run(self, run_id: str) -> TrainingRun:
        for run in self.runs():
            if run.run_id == run_id:
                return run
        raise KeyError(f"unknown training run: {run_id}")

    def erase_run(self, run_id: str) -> None:
        """Forget sentences and logs of a run whose files were deleted."""
        with closing(self._connect()) as db, db:
            db.execute("UPDATE training_runs SET detail=? WHERE run_id=?", ("data deleted", run_id))
            for row in db.execute("SELECT model_id FROM voice_models WHERE run_id=? AND status<>?",
                                  (run_id, ModelStatus.DELETED)).fetchall():
                db.execute("DELETE FROM comparison_pairs WHERE model_id=?", (row["model_id"],))
                db.execute("DELETE FROM model_measurements WHERE model_id=?", (row["model_id"],))
                self._set_status(db, row["model_id"], ModelStatus.DELETED, _now())

    def runs(self) -> list[TrainingRun]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM training_runs ORDER BY started_at").fetchall()
        return [TrainingRun(r["run_id"], r["subject_id"], RunStatus(r["status"]), r["engine"],
                            r["engine_version"], json.loads(r["config_json"]), r["started_at"],
                            r["finished_at"], r["detail"]) for r in rows]

    # Models

    @staticmethod
    def _model(row: sqlite3.Row) -> VoiceModel:
        return VoiceModel(row["model_id"], row["run_id"], row["subject_id"], row["engine"],
                          row["adapter_path"], row["validation_loss"], ModelStatus(row["status"]),
                          row["created_at"])

    def add_model(self, *, model_id: str, run_id: str, subject_id: str, engine: str,
                  adapter_path: Path, validation_loss: float | None) -> VoiceModel:
        """Register a trained model as a candidate and close its run in one transaction."""
        with closing(self._connect()) as db, db:
            now = _now()
            db.execute("INSERT INTO voice_models VALUES (?,?,?,?,?,?,?,?)",
                       (model_id, run_id, subject_id, engine, str(adapter_path), validation_loss,
                        ModelStatus.CANDIDATE, now))
            db.execute("INSERT INTO model_events(model_id,status,occurred_at) VALUES (?,?,?)",
                       (model_id, ModelStatus.CANDIDATE, now))
            db.execute("UPDATE training_runs SET status=?, finished_at=? WHERE run_id=?",
                       (RunStatus.SUCCEEDED, now, run_id))
        return self.model(model_id)

    def model(self, model_id: str) -> VoiceModel:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM voice_models WHERE model_id=?", (model_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown voice model: {model_id}")
        return self._model(row)

    def models(self) -> list[VoiceModel]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM voice_models ORDER BY created_at").fetchall()
        return [self._model(row) for row in rows]

    def promoted(self, subject_id: str) -> VoiceModel | None:
        return next((m for m in self.models()
                     if m.subject_id == subject_id and m.status is ModelStatus.PROMOTED), None)

    def promote(self, model_id: str, *, baseline: str | None = None, first: bool = False) -> VoiceModel:
        """Make a model the active one. Promoting an older model again is the rollback.

        ``baseline`` names what a candidate must have been compared with: the voice in use,
        or "untrained". ``first`` admits the very first voice, which has no predecessor to
        be compared with.
        """
        model = self.model(model_id)
        if model.status is ModelStatus.DELETED:
            raise PromotionBlocked("the data of this model was deleted")
        if model.status is ModelStatus.PROMOTED:
            return model
        pairs = self.pairs(model_id)
        votes = [pair.vote for pair in pairs]
        # A retired model was in use before; going back to it needs no new decision.
        if not first and model.status is not ModelStatus.RETIRED:
            if not votes or None in votes:
                raise PromotionBlocked("every comparison pair must be judged before promotion")
            if model.status is ModelStatus.CANDIDATE and baseline is not None and \
                    {pair.baseline for pair in pairs} != {baseline}:
                raise PromotionBlocked("the voice in use changed after this comparison; compare again")
            wins, losses = votes.count(Vote.TRAINED), votes.count(Vote.BASELINE)
            if wins <= losses:
                raise PromotionBlocked(
                    f"the trained model was not preferred over its baseline ({wins} wins, {losses} losses)")
        with closing(self._connect()) as db, db:
            now = _now()
            for old in db.execute("SELECT model_id FROM voice_models WHERE subject_id=? AND status=? "
                                  "AND model_id<>?",
                                  (model.subject_id, ModelStatus.PROMOTED, model_id)).fetchall():
                self._set_status(db, old["model_id"], ModelStatus.RETIRED, now)
            self._set_status(db, model_id, ModelStatus.PROMOTED, now)
        return self.model(model_id)

    @staticmethod
    def _set_status(db: sqlite3.Connection, model_id: str, status: ModelStatus, now: str) -> None:
        db.execute("UPDATE voice_models SET status=? WHERE model_id=?", (status, model_id))
        db.execute("INSERT INTO model_events(model_id,status,occurred_at) VALUES (?,?,?)",
                   (model_id, status, now))

    def model_events(self, model_id: str) -> list[str]:
        with closing(self._connect()) as db:
            return [r["status"] for r in db.execute(
                "SELECT status FROM model_events WHERE model_id=? ORDER BY event_id", (model_id,))]

    # Listening comparisons

    def replace_pairs(self, model_id: str, pairs: list[tuple[str, str, Path, Path, bool]]) -> None:
        """Store a new comparison; votes on an earlier one no longer apply."""
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM comparison_pairs WHERE model_id=?", (model_id,))
            db.execute("DELETE FROM model_measurements WHERE model_id=?", (model_id,))
            db.executemany("""INSERT INTO comparison_pairs
                (model_id,baseline,text,trained_path,baseline_path,trained_is_a) VALUES (?,?,?,?,?,?)""",
                           [(model_id, baseline, text, str(trained), str(base), int(is_a))
                            for baseline, text, trained, base, is_a in pairs])

    def pairs(self, model_id: str) -> list[ComparisonPair]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM comparison_pairs WHERE model_id=? ORDER BY pair_id",
                              (model_id,)).fetchall()
        return [ComparisonPair(r["pair_id"], r["model_id"], r["baseline"], r["text"],
                               r["trained_path"], r["baseline_path"], bool(r["trained_is_a"]),
                               Vote(r["vote"]) if r["vote"] else None) for r in rows]

    def save_measurements(self, model_id: str, averages: dict[str, Measurement]) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM model_measurements WHERE model_id=?", (model_id,))
            db.executemany("INSERT INTO model_measurements VALUES (?,?,?,?)",
                           [(model_id, source, m.similarity, m.cer) for source, m in averages.items()])

    def measurements(self, model_id: str) -> dict[str, Measurement]:
        """Average per source: the real recordings, the baseline and the trained model."""
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM model_measurements WHERE model_id=?", (model_id,)).fetchall()
        return {r["source"]: Measurement(r["similarity"], r["cer"]) for r in rows}

    def vote(self, pair_id: int, vote: Vote) -> None:
        with closing(self._connect()) as db, db:
            if db.execute("UPDATE comparison_pairs SET vote=? WHERE pair_id=?",
                          (vote, pair_id)).rowcount != 1:
                raise KeyError(f"unknown comparison pair: {pair_id}")
