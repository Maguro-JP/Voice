# MyVoice Implementation Status

Updated: 2027-01-01 (JST)

## Implemented in this foundation branch

- [x] Python package skeleton
- [x] Purpose-scoped consent types and explicit approval gate
- [x] Identity-verification attestation boundary (stub only)
- [x] Persistent local SQLite consent ledger with issue/revoke event history
- [x] Runtime lookup that rejects missing or revoked consent grants
- [x] Adaptive Japanese recording-prompt selector and coverage summary
- [x] PCM WAV preflight metrics: duration, peak, RMS, clipping, sample rate
- [x] Recording silence analysis: configurable dBFS threshold, silence ratio, longest silence, 20 ms level windows
- [x] Quality warnings for excessive silence and long pauses (heuristic; not VAD)
- [x] Explicit-start/stop microphone capture controller and PCM16 WAV writer
- [x] Live per-callback peak/RMS/clipping meter snapshot
- [x] Explicit cancellation that discards the partial WAV safely
- [x] Lazy sounddevice/PortAudio input adapter and input-device enumeration
- [x] Persistent SQLite dataset registry with SHA-256 provenance
- [x] Dataset review states: pending, approved, rejected
- [x] Review decision audit events with reviewer label, note, and timestamp
- [x] Training selector excludes pending/rejected assets and rechecks live consent
- [x] Training selector detects missing or modified audio files
- [x] Dataset intake parses actual PCM WAV data and validates channel count, sample width, sample rate, and duration against supplied metadata
- [x] Unit tests authored for consent, ledger, capture lifecycle, meter/cancel, prompts, dataset review/persistence/training gates, invalid WAV and metadata mismatch rejection, WAV analysis
- [x] Transcript per recording; corrections return the recording to review
- [x] Bundled ITA corpus prompts (public domain, 424 sentences)
- [x] Training pipeline: dataset snapshot, held-out sentences, engine adapter (Irodori-TTS v5 Small, LoRA), run registry
- [x] Consent recheck before, during and after training, and before every synthesis
- [x] Model versions: candidate, promoted, retired; rollback by promoting an earlier model
- [x] Blind listening comparison as the promotion gate
- [x] `myvoice` command line from consent to speech
- [x] Test suite executed on Linux with Python 3.13; training tests use stand-in engine scripts, and the adapter's options are checked against the source of the pinned engine revision
- [x] Real engine run on Linux CPU: import, 20-step training, comparison and synthesis, using 16 clips (84 s) of a synthetic voice. This shows that the pipeline works, not that the voice improves
- [x] Resuming a stopped run from its last complete checkpoint (verified with the real engine on CPU)
- [x] Deletion of recordings, transcripts, training data and models after revocation
- [x] Objective measurements of a comparison: speaker similarity and speech recognition error rate (run with the real models on two sentence pairs; too few to judge quality)

## Not implemented / not verified

- [ ] Voice quality after training, GPU operation, GPU memory use and duration
- [ ] Training defaults (steps, learning rate, minimum recording length) on a real voice
- [ ] Pass marks for the objective measurements; they are informative only

- [ ] Test suite execution in a Python 3.11+ Windows environment
- [ ] Physical microphone and device compatibility testing on Windows
- [ ] Real identity verification and liveness detection
- [ ] Consent UI and user-facing revocation workflow
- [ ] VAD, diarization, transcription, forced alignment, denoising
- [ ] Production-grade phoneme and prosody coverage analysis
- [ ] Conversation-source ingestion and continuous learning
- [ ] Windows desktop GUI and global typing integration

## Next order

1. Recording session UX: countdown, keyboard/UI controls, error recovery and visual feedback.
2. VAD, diarization, transcription and forced alignment with explicit human review.
3. Baseline training experiment with the real engine and the owner's recordings.
4. Trusted identity proofing integration before exposing training.
5. Desktop UI after core contracts stabilize.

## Safety invariants

- Recording is user-initiated and requires an explicit start operation.
- Recording stops through an explicit stop operation; there is no background capture.
- Existing recordings are never overwritten.
- No training registration without an active matching consent grant.
- Consent scopes are never inherited across purposes.
- Revoked grants are rejected by the persistent ledger.
- Identity verification is not implemented by this package.
- Audio stays local; registration hashes but does not upload it.
- Unreviewed third-party speech must not enter a training set.
