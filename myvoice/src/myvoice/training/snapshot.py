"""Freezes which recordings a run may learn from, and which are held out for evaluation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path

from ..consent import ConsentError, ConsentScope
from ..dataset import DatasetAsset, DatasetRegistry, ReviewStatus, verify_asset_audio

MIN_TRAINING_CLIPS = 10
MIN_TRAINING_SECONDS = 60.0
RECOMMENDED_TRAINING_SECONDS = 300.0
MIN_CLIP_SECONDS = 1.0
MAX_CLIP_SECONDS = 60.0
MIN_HELD_OUT_SENTENCES = 2


class DatasetNotReady(ValueError):
    """The approved recordings are not sufficient to start training."""

    def __init__(self, message: str, snapshot: DatasetSnapshot):
        super().__init__(message)
        self.snapshot = snapshot


@dataclass(frozen=True, slots=True)
class SnapshotItem:
    asset_id: str
    path: str = field(compare=False)  # A recording that was only moved is still the same one.
    sha256: str
    duration_seconds: float
    transcript: str
    consent_grant_id: str


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    subject_id: str
    training: tuple[SnapshotItem, ...]
    held_out: tuple[SnapshotItem, ...]
    excluded: dict[str, str]  # asset_id -> reason

    @property
    def training_seconds(self) -> float:
        return sum(item.duration_seconds for item in self.training)

    @property
    def usable_seconds(self) -> float:
        """Length of everything a run would use, for training and for evaluation."""
        return sum(item.duration_seconds for item in self.training + self.held_out)

    @property
    def sufficient(self) -> bool:
        return len(self.training) >= MIN_TRAINING_CLIPS and self.training_seconds >= MIN_TRAINING_SECONDS

    @property
    def grant_ids(self) -> tuple[str, ...]:
        return tuple(sorted({i.consent_grant_id for i in self.training + self.held_out}))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DatasetSnapshot:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return cls(raw["subject_id"], tuple(SnapshotItem(**i) for i in raw["training"]),
                       tuple(SnapshotItem(**i) for i in raw["held_out"]), raw["excluded"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"the list of recordings of a training run cannot be read: {path}") from exc


def _exclusion_reason(asset: DatasetAsset, registry: DatasetRegistry) -> str | None:
    # Consent comes first: a recording of a withdrawn consent is not "waiting for review".
    try:
        grant = registry.ledger.require(asset.consent_grant_id, ConsentScope.BASE_VOICE_TRAINING)
    except ConsentError:
        return "consent_not_active"
    if grant.subject_id != asset.subject_id:
        return "consent_subject_mismatch"
    if asset.review_status is not ReviewStatus.APPROVED:
        return f"review_{asset.review_status.value}"
    if not asset.transcript:
        return "transcript_missing"
    if asset.duration_seconds < MIN_CLIP_SECONDS:
        return "shorter_than_1_second"
    if asset.duration_seconds > MAX_CLIP_SECONDS:
        return "longer_than_60_seconds"
    try:
        verify_asset_audio(asset)
    except FileNotFoundError:
        return "audio_missing"
    except ValueError:
        return "audio_changed_after_registration"
    return None


def _sentence_hash(transcript: str) -> int:
    return int.from_bytes(sha256(transcript.encode("utf-8")).digest()[:8], "big")


def select_recordings(registry: DatasetRegistry, *, subject_id: str) -> DatasetSnapshot:
    """Select eligible recordings and split them by sentence, however few there are.

    The split depends on the sentence only. Retakes of one sentence therefore never
    straddle training and evaluation. A sentence held out because of its hash stays held
    out when the dataset grows, which keeps model versions comparable; one that only
    filled the minimum of a small dataset may move to training later.
    """
    items: list[SnapshotItem] = []
    excluded: dict[str, str] = {}
    seen_audio: set[str] = set()
    for asset in registry.list_assets():
        if asset.subject_id != subject_id:
            continue
        reason = _exclusion_reason(asset, registry)
        if reason is None and asset.sha256 in seen_audio:
            reason = "duplicate_audio"
        if reason is not None:
            excluded[asset.asset_id] = reason
            continue
        seen_audio.add(asset.sha256)
        items.append(SnapshotItem(asset.asset_id, asset.local_path, asset.sha256,
                                  asset.duration_seconds, asset.transcript, asset.consent_grant_id))

    sentences = sorted({item.transcript for item in items}, key=_sentence_hash)
    held_out_sentences = {s for s in sentences if _sentence_hash(s) % 10 == 0}
    for sentence in sentences:
        if len(held_out_sentences) >= MIN_HELD_OUT_SENTENCES:
            break
        held_out_sentences.add(sentence)
    return DatasetSnapshot(
        subject_id,
        tuple(i for i in items if i.transcript not in held_out_sentences),
        tuple(i for i in items if i.transcript in held_out_sentences),
        excluded,
    )


def build_snapshot(registry: DatasetRegistry, *, subject_id: str) -> DatasetSnapshot:
    """The recordings a run starting now learns from. Raises unless they suffice."""
    snapshot = select_recordings(registry, subject_id=subject_id)
    if not snapshot.sufficient:
        raise DatasetNotReady(
            f"training needs at least {MIN_TRAINING_CLIPS} clips and {MIN_TRAINING_SECONDS:.0f} seconds "
            f"besides the held-out sentences; available: {len(snapshot.training)} clips, "
            f"{snapshot.training_seconds:.0f} seconds ({len(snapshot.excluded)} recordings excluded: "
            f"{sorted(set(snapshot.excluded.values()))})", snapshot)
    return snapshot
