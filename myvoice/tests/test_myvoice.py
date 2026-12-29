import struct
import wave
import pytest
from myvoice.audio_quality import inspect_wav
from myvoice.capture import RecordingController, RecordingError, RecordingState
from myvoice.consent import ConsentError, ConsentScope, issue_grant, require_scope
from myvoice.dataset import DatasetRegistry, ReviewStatus, register_recording
from myvoice.ledger import ConsentLedger
from myvoice.prompts import PROMPT_BANK, coverage_summary, select_next_prompt

def grant():
    return issue_grant(subject_id="local-user", scopes={ConsentScope.BASE_VOICE_TRAINING},
                       identity_verified=True, explicitly_approved=True, policy_version="v1")

def write_test_wav(path, *, seconds=2, sample_rate=24000, channels=1):
    frames = int(seconds * sample_rate)
    payload = struct.pack("<h", 1200) * frames * channels
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(payload)

class FakeInput:
    def __init__(self, **kwargs): self.stopped = False
    def start(self, on_audio, on_error): self.on_audio = on_audio; self.on_error = on_error; on_audio(b"\x10\x00" * 240)
    def stop(self): self.stopped = True

def test_identity_and_explicit_approval_are_required():
    with pytest.raises(ConsentError):
        issue_grant(subject_id="u", scopes={ConsentScope.BASE_VOICE_TRAINING}, identity_verified=False, explicitly_approved=True, policy_version="v1")
    with pytest.raises(ConsentError):
        issue_grant(subject_id="u", scopes={ConsentScope.BASE_VOICE_TRAINING}, identity_verified=True, explicitly_approved=False, policy_version="v1")

def test_scopes_are_not_inherited():
    with pytest.raises(ConsentError): require_scope(grant(), ConsentScope.SINGING_TRAINING)

def test_adaptive_prompts_cover_bank():
    assert select_next_prompt(set()) is not None
    ids = {p.prompt_id for p in PROMPT_BANK}
    assert select_next_prompt(ids) is None
    assert sum(coverage_summary(ids).values()) == len(PROMPT_BANK)

def test_dataset_registration_starts_pending_and_requires_review(tmp_path):
    audio = tmp_path / "sample.wav"; write_test_wav(audio)
    ledger = ConsentLedger(tmp_path / "consent.sqlite3"); issued = ledger.issue(grant())
    registry = DatasetRegistry(tmp_path / "dataset.sqlite3", ledger)
    asset = register_recording(audio, asset_id="a1", subject_id="local-user", duration_seconds=2,
                               sample_rate_hz=24000, consent_grant_id=issued.grant_id,
                               ledger=ledger, registry=registry)
    assert len(asset.sha256) == 64
    assert asset.review_status == ReviewStatus.PENDING
    assert registry.training_assets(subject_id="local-user") == []
    with pytest.raises(PermissionError):
        registry.register(audio, asset_id="a2", subject_id="other", duration_seconds=2,
                          sample_rate_hz=24000, consent_grant_id=issued.grant_id)
    approved = registry.review("a1", approve=True, reviewer="owner", note="voice verified")
    assert approved.review_status == ReviewStatus.APPROVED
    assert len(registry.training_assets(subject_id="local-user")) == 1
    assert registry.review_events("a1")[0]["status"] == "approved"




def test_dataset_registration_rejects_non_wav_and_metadata_mismatch(tmp_path):
    ledger = ConsentLedger(tmp_path / "consent.sqlite3")
    issued = ledger.issue(grant())
    registry = DatasetRegistry(tmp_path / "dataset.sqlite3", ledger)
    invalid = tmp_path / "not-a-wav.wav"
    invalid.write_bytes(b"not a wav file")
    with pytest.raises(ValueError, match="valid uncompressed PCM WAV"):
        registry.register(invalid, asset_id="invalid", subject_id="local-user",
                          duration_seconds=2, sample_rate_hz=24000,
                          consent_grant_id=issued.grant_id)
    valid = tmp_path / "valid.wav"
    write_test_wav(valid, seconds=1)
    with pytest.raises(ValueError, match="duration does not match"):
        registry.register(valid, asset_id="mismatch", subject_id="local-user",
                          duration_seconds=2, sample_rate_hz=24000,
                          consent_grant_id=issued.grant_id)
    with pytest.raises(ValueError, match="sample rate does not match"):
        registry.register(valid, asset_id="rate-mismatch", subject_id="local-user",
                          duration_seconds=1, sample_rate_hz=48000,
                          consent_grant_id=issued.grant_id)

def test_dataset_review_state_persists_across_registry_instances(tmp_path):
    audio = tmp_path / "sample.wav"; write_test_wav(audio)
    ledger = ConsentLedger(tmp_path / "consent.sqlite3"); issued = ledger.issue(grant())
    database = tmp_path / "dataset.sqlite3"
    first = DatasetRegistry(database, ledger)
    first.register(audio, asset_id="persisted", subject_id="local-user", duration_seconds=2,
                   sample_rate_hz=24000, consent_grant_id=issued.grant_id)
    first.review("persisted", approve=True, reviewer="owner", note="checked")
    reopened = DatasetRegistry(database, ledger)
    asset = reopened.get("persisted")
    assert asset.review_status == ReviewStatus.APPROVED
    assert asset.reviewer == "owner"
    assert len(reopened.training_assets(subject_id="local-user")) == 1


def test_dataset_rejected_assets_never_enter_training_set(tmp_path):
    audio = tmp_path / "sample.wav"; audio.write_bytes(b"local-only-audio")
    ledger = ConsentLedger(tmp_path / "consent.sqlite3"); issued = ledger.issue(grant())
    registry = DatasetRegistry(tmp_path / "dataset.sqlite3", ledger)
    registry.register(audio, asset_id="a1", subject_id="local-user", duration_seconds=2,
                      sample_rate_hz=24000, consent_grant_id=issued.grant_id)
    rejected = registry.review("a1", approve=False, reviewer="owner", note="wrong speaker")
    assert rejected.review_status == ReviewStatus.REJECTED
    assert registry.training_assets(subject_id="local-user") == []


def test_dataset_training_rechecks_revocation_and_audio_integrity(tmp_path):
    audio = tmp_path / "sample.wav"; write_test_wav(audio)
    ledger = ConsentLedger(tmp_path / "consent.sqlite3"); issued = ledger.issue(grant())
    registry = DatasetRegistry(tmp_path / "dataset.sqlite3", ledger)
    registry.register(audio, asset_id="a1", subject_id="local-user", duration_seconds=2,
                      sample_rate_hz=24000, consent_grant_id=issued.grant_id)
    registry.review("a1", approve=True, reviewer="owner")
    write_test_wav(audio, seconds=1)
    with pytest.raises(ValueError, match="changed after registration"):
        registry.training_assets(subject_id="local-user")
    write_test_wav(audio)
    ledger.revoke(issued.grant_id)
    with pytest.raises(ConsentError, match="revoked"):
        registry.training_assets(subject_id="local-user")


def test_dataset_review_is_one_way_and_audited(tmp_path):
    audio = tmp_path / "sample.wav"; write_test_wav(audio)
    ledger = ConsentLedger(tmp_path / "consent.sqlite3"); issued = ledger.issue(grant())
    registry = DatasetRegistry(tmp_path / "dataset.sqlite3", ledger)
    registry.register(audio, asset_id="a1", subject_id="local-user", duration_seconds=2,
                      sample_rate_hz=24000, consent_grant_id=issued.grant_id)
    with pytest.raises(ValueError, match="reviewer must not be empty"):
        registry.review("a1", approve=True, reviewer=" ")
    registry.review("a1", approve=False, reviewer="owner")
    with pytest.raises(ValueError, match="only pending"):
        registry.review("a1", approve=True, reviewer="owner")
    assert registry.list_assets(ReviewStatus.REJECTED)[0].asset_id == "a1"


def test_revocation_blocks_dataset_registration(tmp_path):
    audio = tmp_path / "sample.wav"; audio.write_bytes(b"local-only-audio")
    ledger = ConsentLedger(tmp_path / "consent.sqlite3"); issued = ledger.issue(grant()); ledger.revoke(issued.grant_id)
    registry = DatasetRegistry(tmp_path / "dataset.sqlite3", ledger)
    with pytest.raises(ConsentError, match="revoked"):
        registry.register(audio, asset_id="a1", subject_id="local-user", duration_seconds=2,
                          sample_rate_hz=24000, consent_grant_id=issued.grant_id)


def test_ledger_persists_grant_and_rejects_revoked_grant(tmp_path):
    ledger = ConsentLedger(tmp_path / "consent.sqlite3"); issued = ledger.issue(grant())
    assert ledger.require(issued.grant_id, ConsentScope.BASE_VOICE_TRAINING).subject_id == issued.subject_id
    assert ledger.events(issued.grant_id)[0]["event_type"] == "issued"
    ledger.revoke(issued.grant_id)
    with pytest.raises(ConsentError, match="revoked"): ledger.require(issued.grant_id, ConsentScope.BASE_VOICE_TRAINING)
    with pytest.raises(ConsentError): ledger.revoke(issued.grant_id)

def test_ledger_rejects_unknown_grant(tmp_path):
    with pytest.raises(ConsentError): ConsentLedger(tmp_path / "consent.sqlite3").require("missing", ConsentScope.BASE_VOICE_TRAINING)

def test_capture_writes_pcm16_wav_and_returns_duration(tmp_path):
    recorder = RecordingController(lambda **kwargs: FakeInput(**kwargs)); output = tmp_path / "capture.wav"
    recorder.start(output, sample_rate_hz=24000, channels=1)
    assert recorder.state == RecordingState.RECORDING
    result = recorder.stop()
    assert recorder.state == RecordingState.IDLE
    assert result.frames == 240 and result.duration_seconds == pytest.approx(0.01)
    with wave.open(str(output), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (24000, 1, 2, 240)

def test_capture_exposes_live_audio_level_snapshot(tmp_path):
    recorder = RecordingController(lambda **kwargs: FakeInput(**kwargs))
    recorder.start(tmp_path / "meter.wav", sample_rate_hz=24000, channels=1)
    level = recorder.level
    assert level.frames_received == 240
    assert level.peak_normalized == pytest.approx(16 / 32768)
    assert level.rms_normalized == pytest.approx(16 / 32768)
    recorder.stop()


def test_capture_cancel_discards_partial_recording(tmp_path):
    output = tmp_path / "cancelled.wav"
    recorder = RecordingController(lambda **kwargs: FakeInput(**kwargs))
    recorder.start(output)
    recorder.cancel()
    assert recorder.state == RecordingState.IDLE
    assert not output.exists()


def test_capture_requires_stop_and_never_overwrites(tmp_path):
    recorder = RecordingController(lambda **kwargs: FakeInput(**kwargs)); output = tmp_path / "capture.wav"
    recorder.start(output)
    with pytest.raises(RecordingError): recorder.start(tmp_path / "second.wav")
    recorder.stop()
    with pytest.raises(FileExistsError): recorder.start(output)

def test_capture_rejects_empty_audio(tmp_path):
    class SilentInput(FakeInput):
        def start(self, on_audio, on_error): self.on_audio = on_audio; self.on_error = on_error
    recorder = RecordingController(lambda **kwargs: SilentInput(**kwargs))
    with pytest.raises(RecordingError, match="no audio frames"):
        recorder.start(tmp_path / "empty.wav"); recorder.stop()

def test_wav_quality_metrics(tmp_path):
    audio = tmp_path / "tone.wav"; samples = [8000 if i % 2 else -8000 for i in range(24000)]
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000)
        wav.writeframes(b"".join(struct.pack("<h", x) for x in samples))
    report = inspect_wav(audio)
    assert report.duration_seconds == 1 and report.sample_rate_hz == 24000
    assert report.peak_normalized > 0.2 and "possible_clipping" not in report.warnings


def test_wav_quality_reports_silence_ratio_and_longest_silence(tmp_path):
    audio = tmp_path / "speech_with_pause.wav"
    samples = ([0] * 24000) + ([12000] * 24000) + ([0] * 48000)
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000)
        wav.writeframes(b"".join(struct.pack("<h", x) for x in samples))
    report = inspect_wav(audio)
    assert report.silence_ratio == pytest.approx(0.75, abs=0.02)
    assert report.longest_silence_seconds == pytest.approx(2.0, abs=0.02)
    assert "more_than_half_recording_is_silence" in report.warnings
    assert "long_silence_detected" in report.warnings
    assert len(report.level_windows) == 200


def test_wav_quality_rejects_invalid_silence_threshold(tmp_path):
    with pytest.raises(ValueError, match="silence_threshold_dbfs"):
        inspect_wav(tmp_path / "unused.wav", silence_threshold_dbfs=0)
