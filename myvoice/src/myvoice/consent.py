"""Purpose-scoped consent gates. Identity proofing is an external integration."""
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

class ConsentScope(StrEnum):
    BASE_VOICE_TRAINING = "base_voice_training"
    CONVERSATION_TRAINING = "conversation_training"
    ACTING_TRAINING = "acting_training"
    SINGING_TRAINING = "singing_training"
    EXTERNAL_APP_USE = "external_app_use"
    MODEL_EXPORT = "model_export"

@dataclass(frozen=True, slots=True)
class ConsentGrant:
    grant_id: str
    subject_id: str
    scopes: frozenset[ConsentScope]
    policy_version: str
    verified_at: datetime
    approved_at: datetime
    revoked_at: datetime | None = None

    @property
    def active(self) -> bool:
        return self.revoked_at is None

class ConsentError(PermissionError):
    pass

def issue_grant(*, subject_id: str, scopes: set[ConsentScope],
                identity_verified: bool, explicitly_approved: bool,
                policy_version: str) -> ConsentGrant:
    if not subject_id.strip():
        raise ValueError("subject_id must not be empty")
    if not scopes:
        raise ValueError("at least one consent scope is required")
    if not identity_verified:
        raise ConsentError("identity verification is required")
    if not explicitly_approved:
        raise ConsentError("explicit approval is required")
    if not policy_version.strip():
        raise ValueError("policy_version must not be empty")
    now = datetime.now(timezone.utc)
    return ConsentGrant(str(uuid4()), subject_id, frozenset(scopes),
                        policy_version, now, now)

def require_scope(grant: ConsentGrant | None, scope: ConsentScope) -> None:
    if grant is None or not grant.active:
        raise ConsentError("an active consent grant is required")
    if scope not in grant.scopes:
        raise ConsentError(f"missing consent scope: {scope.value}")
