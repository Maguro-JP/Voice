"""Consent-gated local recording metadata registry."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from .consent import ConsentScope
from .ledger import ConsentLedger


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


def register_recording(path: str | Path, *, asset_id: str, subject_id: str,
                       duration_seconds: float, sample_rate_hz: int,
                       consent_grant_id: str,
                       ledger: ConsentLedger) -> DatasetAsset:
    """Register a local recording only after a live ledger check.

    Passing a previously-issued in-memory grant is intentionally insufficient:
    revocation must take effect even when callers retain stale objects.
    """
    grant = ledger.require(consent_grant_id, ConsentScope.BASE_VOICE_TRAINING)
    if grant.subject_id != subject_id:
        raise PermissionError("consent subject does not match recording subject")
    if not asset_id.strip():
        raise ValueError("asset_id must not be empty")
    file_path = Path(path).expanduser().resolve(strict=True)
    if not file_path.is_file():
        raise ValueError("recording path must be a file")
    if duration_seconds <= 0 or sample_rate_hz <= 0:
        raise ValueError("recording metadata must be positive")
    digest = sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return DatasetAsset(asset_id, subject_id, str(file_path), digest.hexdigest(),
                        duration_seconds, sample_rate_hz, consent_grant_id,
                        datetime.now(timezone.utc))
