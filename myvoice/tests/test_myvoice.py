import struct
import wave
import pytest
from myvoice.audio_quality import inspect_wav
from myvoice.consent import ConsentError, ConsentScope, issue_grant, require_scope
from myvoice.dataset import register_recording
from myvoice.ledger import ConsentLedger
from myvoice.prompts import PROMPT_BANK, coverage_summary, select_next_prompt

def grant():
    return issue_grant(subject_id="local-user", scopes={ConsentScope.BASE_VOICE_TRAINING},
                       identity_verified=True, explicitly_approved=True, policy_version="v1")

def test_identity_and_explicit_approval_are_required():
    with pytest.raises(ConsentError):
        issue_grant(subject_id="u", scopes={ConsentScope.BASE_VOICE_TRAINING},
                    identity_verified=False, explicitly_approved=True, policy_version="v1")
    with pytest.raises(ConsentError):
        issue_grant(subject_id="u", scopes={ConsentScope.BASE_VOICE_TRAINING},
                    identity_verified=True, explicitly_approved=False, policy_version="v1")

def test_scopes_are_not_inherited():
    with pytest.raises(ConsentError):
        require_scope(grant(), ConsentScope.SINGING_TRAINING)

def test_adaptive_prompts_cover_bank():
    assert select_next_prompt(set()) is not None
    all_ids = {p.prompt_id for p in PROMPT_BANK}
    assert select_next_prompt(all_ids) is None
    assert sum(coverage_summary(all_ids).values()) == len(PROMPT_BANK)

def test_dataset_registration_requires_persisted_consent_and_hashes_file(tmp_path):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"local-only-audio")
    ledger = ConsentLedger(tmp_path / "consent.sqlite3")
    issued = ledger.issue(grant())
    asset = register_recording(audio, asset_id="a1", subject_id="local-user",
                               duration_seconds=2, sample_rate_hz=24000,
                               consent_grant_id=issued.grant_id, ledger=ledger)
    assert len(asset.sha256) == 64
    with pytest.raises(PermissionError):
        register_recording(audio, asset_id="a2", subject_id="other",
                           duration_seconds=2, sample_rate_hz=24000,
                           consent_grant_id=issued.grant_id, ledger=ledger)

def test_revocation_blocks_dataset_registration_even_with_stale_grant(tmp_path):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"local-only-audio")
    ledger = ConsentLedger(tmp_path / "consent.sqlite3")
    issued = ledger.issue(grant())
    ledger.revoke(issued.grant_id)
    with pytest.raises(ConsentError, match="revoked"):
        register_recording(audio, asset_id="a1", subject_id="local-user",
                           duration_seconds=2, sample_rate_hz=24000,
                           consent_grant_id=issued.grant_id, ledger=ledger)

def test_ledger_persists_grant_and_rejects_revoked_grant(tmp_path):
    ledger = ConsentLedger(tmp_path / "consent.sqlite3")
    issued = ledger.issue(grant())
    restored = ledger.require(issued.grant_id, ConsentScope.BASE_VOICE_TRAINING)
    assert restored.subject_id == issued.subject_id
    assert ledger.events(issued.grant_id)[0]["event_type"] == "issued"
    ledger.revoke(issued.grant_id)
    with pytest.raises(ConsentError, match="revoked"):
        ledger.require(issued.grant_id, ConsentScope.BASE_VOICE_TRAINING)
    with pytest.raises(ConsentError):
        ledger.revoke(issued.grant_id)

def test_ledger_rejects_unknown_grant(tmp_path):
    ledger = ConsentLedger(tmp_path / "consent.sqlite3")
    with pytest.raises(ConsentError):
        ledger.require("not-a-real-grant", ConsentScope.BASE_VOICE_TRAINING)

def test_wav_quality_metrics(tmp_path):
    audio = tmp_path / "tone.wav"
    samples = [8000 if i % 2 else -8000 for i in range(24000)]
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000)
        wav.writeframes(b"".join(struct.pack("<h", x) for x in samples))
    report = inspect_wav(audio)
    assert report.duration_seconds == 1
    assert report.sample_rate_hz == 24000
    assert report.peak_normalized > 0.2
    assert "possible_clipping" not in report.warnings
