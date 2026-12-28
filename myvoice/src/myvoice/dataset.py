"""Consent-gated local recording metadata registry."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from .consent import ConsentGrant, ConsentScope, require_scope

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
                       grant: ConsentGrant | None) -> DatasetAsset:
    require_scope(grant, ConsentScope.BASE_VOICE_TRAINING)
    if grant.subject_id != subject_id:
        raise PermissionError("consent subject does not match recording subject")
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
                        duration_seconds, sample_rate_hz, grant.grant_id,
                        datetime.now(timezone.utc))
