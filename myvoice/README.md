# MyVoice — Foundation

MyVoice builds and improves the owner's own voice profile. This foundation
provides purpose-scoped consent, a persistent SQLite consent ledger, adaptive
Japanese recording prompts, local WAV capture, WAV preflight analysis, and
local dataset registration, review workflow, and training eligibility checks.

## Development (Windows)

Requires Python 3.11+. From this directory:

    py -m venv .venv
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
    print(result.duration_seconds, result.path

    # Or discard an incomplete recording:
    recorder.start("recordings/discard-me.wav")
    recorder.cancel())

Recording starts only when start() is called and ends only when stop() is
called. Existing output files are never overwritten. Captures are local PCM16
WAV; no upload or background recording is performed.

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
- No production voice model or training pipeline exists yet.
