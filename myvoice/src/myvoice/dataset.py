"""Persistent, consent-gated local dataset registry and review workflow."""
from __future__ import annotations

import math
import sqlite3
import wave
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from hashlib import sha256
from pathlib import Path

from .audio_quality import inspect_wav
from .consent import ConsentScope
from .ledger import ConsentLedger


class ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class DatasetAsset:
    asset_id: str
    subject_id: str
    local_path: str
    sha256: str
    duration_seconds: float
    sample_rate_hz: int
    consent_grant_id: str
    registered_at: datetime
    review_status: ReviewStatus = ReviewStatus.PENDING
    reviewed_at: datetime | None = None
    reviewer: str | None = None
    review_note: str | None = None
    transcript: str | None = None


def normalize_transcript(text: str) -> str:
    """Return a single-line transcript; an empty one cannot be used for training."""
    normalized = " ".join(text.split())
    if not normalized:
        raise ValueError("transcript must not be empty")
    return normalized


def _digest_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


digest_file = _digest_file


def verify_asset_audio(asset: DatasetAsset) -> None:
    """Raise unless the recording is still the file that was registered."""
    path = Path(asset.local_path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset audio is missing: {asset.asset_id}")
    if _digest_file(path) != asset.sha256:
        raise ValueError(f"dataset audio changed after registration: {asset.asset_id}")


class DatasetRegistry:
    """SQLite metadata registry. Audio remains at its local filesystem path."""

    def __init__(self, database_path: str | Path, ledger: ConsentLedger):
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger
        self._initialize()

    def _connect(self):
        db = sqlite3.connect(self.database_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete = ON")  # Overwrite deleted text in the file.
        return db

    def _initialize(self):
        with closing(self._connect()) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS dataset_assets (
                    asset_id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    duration_seconds REAL NOT NULL CHECK(duration_seconds > 0),
                    sample_rate_hz INTEGER NOT NULL CHECK(sample_rate_hz > 0),
                    consent_grant_id TEXT NOT NULL,
                    registered_at TEXT NOT NULL,
                    review_status TEXT NOT NULL CHECK(review_status IN ('pending','approved','rejected')),
                    reviewed_at TEXT,
                    reviewer TEXT,
                    review_note TEXT
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS dataset_review_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    asset_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('approved','rejected')),
                    reviewer TEXT NOT NULL,
                    note TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    FOREIGN KEY(asset_id) REFERENCES dataset_assets(asset_id)
                )
            """)
            # Databases created before transcripts existed gain the column in place.
            columns = {row["name"] for row in db.execute("PRAGMA table_info(dataset_assets)")}
            if "transcript" not in columns:
                db.execute("ALTER TABLE dataset_assets ADD COLUMN transcript TEXT")

    @staticmethod
    def _from_row(row: sqlite3.Row) -> DatasetAsset:
        return DatasetAsset(
            asset_id=row["asset_id"], subject_id=row["subject_id"],
            local_path=row["local_path"], sha256=row["sha256"],
            duration_seconds=row["duration_seconds"], sample_rate_hz=row["sample_rate_hz"],
            consent_grant_id=row["consent_grant_id"],
            registered_at=datetime.fromisoformat(row["registered_at"]),
            review_status=ReviewStatus(row["review_status"]),
            reviewed_at=datetime.fromisoformat(row["reviewed_at"]) if row["reviewed_at"] else None,
            reviewer=row["reviewer"], review_note=row["review_note"],
            transcript=row["transcript"],
        )

    def register(self, path: str | Path, *, asset_id: str, subject_id: str,
                 duration_seconds: float, sample_rate_hz: int,
                 consent_grant_id: str, transcript: str | None = None) -> DatasetAsset:
        if transcript is not None:
            transcript = normalize_transcript(transcript)
        grant = self.ledger.require(consent_grant_id, ConsentScope.BASE_VOICE_TRAINING)
        if grant.subject_id != subject_id:
            raise PermissionError("consent subject does not match recording subject")
        if not asset_id.strip():
            raise ValueError("asset_id must not be empty")
        if not math.isfinite(duration_seconds) or duration_seconds <= 0 or sample_rate_hz < 16000:
            raise ValueError("recording duration must be positive and sample rate at least 16000 Hz")
        file_path = Path(path).expanduser().resolve(strict=True)
        if not file_path.is_file():
            raise ValueError("recording path must be a file")
        try:
            quality = inspect_wav(file_path)
        except (OSError, EOFError, wave.Error, ValueError) as exc:
            raise ValueError(f"recording must be a valid uncompressed PCM WAV: {exc}") from exc
        if quality.channels not in (1, 2):
            raise ValueError("recording must be mono or stereo")
        if quality.sample_width_bytes not in (1, 2, 3, 4):
            raise ValueError("recording must use 8-, 16-, 24-, or 32-bit PCM")
        if quality.duration_seconds <= 0 or quality.sample_rate_hz < 16000:
            raise ValueError("WAV duration must be positive and sample rate at least 16000 Hz")
        if quality.sample_rate_hz != sample_rate_hz:
            raise ValueError("supplied sample rate does not match WAV metadata")
        if not math.isclose(quality.duration_seconds, duration_seconds, rel_tol=0.0, abs_tol=0.05):
            raise ValueError("supplied duration does not match WAV metadata")
        now = datetime.now(timezone.utc)
        asset = DatasetAsset(asset_id, subject_id, str(file_path), _digest_file(file_path),
                             quality.duration_seconds, quality.sample_rate_hz, consent_grant_id, now,
                             transcript=transcript)
        with closing(self._connect()) as db, db:
            db.execute("""
                INSERT INTO dataset_assets
                (asset_id,subject_id,local_path,sha256,duration_seconds,sample_rate_hz,
                 consent_grant_id,registered_at,review_status,transcript)
                VALUES (?,?,?,?,?,?,?,?,?,?)
            """, (asset.asset_id, asset.subject_id, asset.local_path, asset.sha256,
                  asset.duration_seconds, asset.sample_rate_hz, asset.consent_grant_id,
                  asset.registered_at.isoformat(), asset.review_status.value,
                  asset.transcript))
        return asset

    def get(self, asset_id: str) -> DatasetAsset:
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT * FROM dataset_assets WHERE asset_id=?", (asset_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown dataset asset: {asset_id}")
        return self._from_row(row)

    def list_assets(self, status: ReviewStatus | None = None) -> list[DatasetAsset]:
        with closing(self._connect()) as db, db:
            if status is None:
                rows = db.execute("SELECT * FROM dataset_assets ORDER BY registered_at, asset_id").fetchall()
            else:
                rows = db.execute("SELECT * FROM dataset_assets WHERE review_status=? ORDER BY registered_at, asset_id",
                                  (status.value,)).fetchall()
        return [self._from_row(row) for row in rows]

    def set_transcript(self, asset_id: str, transcript: str) -> DatasetAsset:
        """Set or correct what is spoken in a recording.

        An approval covers the audio together with its transcript, so changing the
        transcript returns the asset to ``pending`` and it must be reviewed again.
        Past decisions stay in the review events.
        """
        transcript = normalize_transcript(transcript)
        if self.get(asset_id).transcript == transcript:
            return self.get(asset_id)
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE dataset_assets SET transcript=?, review_status='pending',
                    reviewed_at=NULL, reviewer=NULL, review_note=NULL
                WHERE asset_id=?
            """, (transcript, asset_id))
        return self.get(asset_id)

    def relocate(self, asset_id: str, path: str | Path) -> DatasetAsset:
        """Point a recording to the place its unchanged audio file was moved to."""
        file_path = Path(path).expanduser().resolve(strict=True)
        if _digest_file(file_path) != self.get(asset_id).sha256:
            raise ValueError("the file holds different audio than the registered recording")
        with closing(self._connect()) as db, db:
            db.execute("UPDATE dataset_assets SET local_path=? WHERE asset_id=?", (str(file_path), asset_id))
        return self.get(asset_id)

    def forget(self, asset_id: str) -> None:
        """Remove a recording's metadata, transcript and review notes. Files are not touched."""
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM dataset_review_events WHERE asset_id=?", (asset_id,))
            db.execute("DELETE FROM dataset_assets WHERE asset_id=?", (asset_id,))

    def review(self, asset_id: str, *, approve: bool, reviewer: str, note: str = "",
               redo: bool = False) -> DatasetAsset:
        """Record a decision. ``redo`` replaces an earlier one; both stay in the review events."""
        if not reviewer.strip():
            raise ValueError("reviewer must not be empty")
        now = datetime.now(timezone.utc)
        status = ReviewStatus.APPROVED if approve else ReviewStatus.REJECTED
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT * FROM dataset_assets WHERE asset_id=?", (asset_id,)).fetchone()
            if row is None:
                raise KeyError(f"unknown dataset asset: {asset_id}")
            if row["review_status"] != ReviewStatus.PENDING.value and not redo:
                raise ValueError("only pending assets can be reviewed")
            cursor = db.execute("""
                UPDATE dataset_assets SET review_status=?, reviewed_at=?, reviewer=?, review_note=?
                WHERE asset_id=? AND review_status=?
            """, (status.value, now.isoformat(), reviewer.strip(), note, asset_id, row["review_status"]))
            if cursor.rowcount != 1:
                raise ValueError("asset review state changed concurrently")
            db.execute("""
                INSERT INTO dataset_review_events(asset_id,status,reviewer,note,occurred_at)
                VALUES(?,?,?,?,?)
            """, (asset_id, status.value, reviewer.strip(), note, now.isoformat()))
        return self.get(asset_id)

    def review_events(self, asset_id: str) -> list[dict[str, str]]:
        with closing(self._connect()) as db, db:
            rows = db.execute("""
                SELECT status, reviewer, note, occurred_at FROM dataset_review_events
                WHERE asset_id=? ORDER BY event_id
            """, (asset_id,)).fetchall()
        return [dict(row) for row in rows]

    def training_assets(self, *, subject_id: str) -> list[DatasetAsset]:
        """Return approved assets only, rechecking consent and file integrity now."""
        candidates = [asset for asset in self.list_assets(ReviewStatus.APPROVED)
                      if asset.subject_id == subject_id]
        eligible = []
        for asset in candidates:
            grant = self.ledger.require(asset.consent_grant_id, ConsentScope.BASE_VOICE_TRAINING)
            if grant.subject_id != subject_id:
                raise PermissionError("consent subject does not match dataset subject")
            verify_asset_audio(asset)
            eligible.append(asset)
        return eligible


def register_recording(path: str | Path, *, asset_id: str, subject_id: str,
                       duration_seconds: float, sample_rate_hz: int,
                       consent_grant_id: str, ledger: ConsentLedger,
                       registry: DatasetRegistry | None = None) -> DatasetAsset:
    """Compatibility entry point; persistent review requires a DatasetRegistry."""
    if registry is None:
        registry = DatasetRegistry(Path(path).expanduser().resolve().parent / "myvoice-dataset.sqlite3", ledger)
    return registry.register(path, asset_id=asset_id, subject_id=subject_id,
                             duration_seconds=duration_seconds, sample_rate_hz=sample_rate_hz,
                             consent_grant_id=consent_grant_id)
