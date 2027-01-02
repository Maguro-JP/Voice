# MyVoice — Foundation

MyVoice builds and improves the owner's own voice profile. This foundation
provides purpose-scoped consent, a persistent SQLite consent ledger, adaptive
Japanese recording prompts, local WAV capture, WAV preflight analysis, and
local dataset registration, review workflow, and training eligibility checks.

The `myvoice` command covers the whole path from consent to a trained voice; see
[docs/TRAINING.md](../docs/TRAINING.md). The sections below describe the Python API.

## Development (Windows)

Requires Python 3.11+. From this directory:

    py -m venv .venv
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force   # allows Activate.ps1 in this window only
    .\.venv\Scripts\Activate.ps1
    python -m pip install -e ".[dev,audio]"
    pytest

Microphone support uses sounddevice/PortAudio. If device enumeration fails,
check Windows microphone privacy permissions and the selected Windows input
device. list_input_devices() returns input-capable devices; pass the chosen
device index to RecordingController.start().

## Recording API

    from myvoice.capture import create_windows_recorder, list_input_devices

    print(list_input_devices())
    recorder = create_windows_recorder()
    recorder.start("recordings/session-001.wav", sample_rate_hz=24000,
                   channels=1, device=None)
    print(recorder.level.peak_normalized, recorder.level.rms_normalized)
    result = recorder.stop()
    print(result.duration_seconds, result.path)

    # Or discard an incomplete recording:
    recorder.start("recordings/discard-me.wav")
    recorder.cancel()

Recording starts only when start() is called and ends only when stop() is
called. Existing output files are never overwritten. Captures are local PCM16
WAV; no upload or background recording is performed.

## Dataset review and training selection

    from myvoice.consent import ConsentScope, issue_grant
    from myvoice.ledger import ConsentLedger
    from myvoice.dataset import DatasetRegistry

    ledger = ConsentLedger("data/consent.sqlite3")
    grant = issue_grant(
        subject_id="local-user",
        scopes={ConsentScope.BASE_VOICE_TRAINING},
        identity_verified=True,       # development stub; not identity proof
        explicitly_approved=True,
        policy_version="v1",
    )
    ledger.issue(grant)

    registry = DatasetRegistry("data/dataset.sqlite3", ledger)
    asset = registry.register(
        "recordings/session-001.wav",
        asset_id="session-001",
        subject_id="local-user",
        duration_seconds=12.4,
        sample_rate_hz=24000,
        consent_grant_id=grant.grant_id,
    )
    # New assets are pending and cannot be used for training.
    registry.review(asset.asset_id, approve=True, reviewer="owner",
                    note="speaker and recording checked")
    approved_assets = registry.training_assets(subject_id="local-user")

Registration parses the actual PCM WAV and checks its channel count, sample width,
sample rate, and duration against the supplied metadata (duration tolerance: 50 ms).
Training selection revalidates consent and the recording's SHA-256 immediately
before returning the approved asset metadata. The actual model trainer must call
this selector at each training job start; do not cache a previously approved
asset list across consent changes.

## Consent and data boundaries

- Consent grants and issue/revocation events are stored in a local SQLite database.
- A grant must be checked against the ledger at the time it is used; an in-memory
  grant object alone is not proof that consent remains active.
- No audio is uploaded; dataset registration stores a local path and SHA-256 only.
- New recordings enter the `pending` review state. Only explicitly approved assets can be selected for training.
- Approval/rejection decisions are timestamped and recorded with reviewer label and note; this is an audit trail, not reviewer authentication.
- Training selection rechecks the live consent ledger and verifies the file still matches its registration SHA-256.
- Rejected or pending assets are never returned to the training selector.
- Identity verification is an integration boundary, not implemented here.
  The current boolean attestation is a development stub. Production UI must
  not let an arbitrary user self-assert it.
- The ledger stores consent metadata only, not audio or identity documents.
- Training drives an external engine; only a short run on synthetic speech has been verified so far.
