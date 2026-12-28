# MyVoice Implementation Status

Updated: 2026-12-28

## Implemented in this foundation branch

- [x] Python package skeleton
- [x] Purpose-scoped consent types and explicit approval gate
- [x] Identity-verification attestation boundary (stub only)
- [x] Persistent local SQLite consent ledger with issue/revoke event history
- [x] Runtime lookup that rejects missing or revoked consent grants
- [x] Adaptive Japanese recording-prompt selector and coverage summary
- [x] PCM WAV preflight metrics: duration, peak, RMS, clipping, sample rate
- [x] Explicit-start/stop microphone capture controller and PCM16 WAV writer
- [x] Lazy sounddevice/PortAudio input adapter and input-device enumeration
- [x] Local dataset metadata registration with SHA-256 and live consent lookup
- [x] Unit tests authored for consent, ledger, capture lifecycle, prompts, dataset registration, WAV analysis

## Not implemented / not verified

- [ ] Test suite execution in a Python 3.11+ Windows environment
- [ ] Physical microphone and device compatibility testing on Windows
- [ ] Real identity verification and liveness detection
- [ ] Consent UI and user-facing revocation workflow
- [ ] VAD, diarization, transcription, forced alignment, denoising
- [ ] Production-grade phoneme and prosody coverage analysis
- [ ] Voice model training / fine-tuning
- [ ] Model evaluation, versioning, promotion, rollback
- [ ] Conversation-source ingestion and continuous learning
- [ ] Windows desktop GUI and global typing integration

## Next order

1. Recording session UX: input-level meter, countdown, cancel and recovery.
2. Dataset provenance, review states, and consent re-check at training time.
3. Model-engine adapter and reproducible baseline TTS experiment.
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
