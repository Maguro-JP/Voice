# MyVoice Implementation Status

Updated: 2026-12-28

## Implemented in this foundation branch

- [x] Python package skeleton
- [x] Purpose-scoped consent types and explicit approval gate
- [x] Identity-verification attestation boundary (stub only)
- [x] Adaptive Japanese recording-prompt selector and coverage summary
- [x] PCM WAV preflight metrics: duration, peak, RMS, clipping, sample rate
- [x] Local dataset metadata registration with SHA-256 and subject matching
- [x] Unit tests for consent, prompt selection, dataset registration, WAV analysis

## Not implemented / not verified

- [ ] Real identity verification and liveness detection
- [ ] Persistent consent ledger, UI, revocation workflow
- [ ] Microphone recording UI and device selection
- [ ] VAD, diarization, transcription, forced alignment, denoising
- [ ] Production-grade phoneme and prosody coverage analysis
- [ ] Voice model training / fine-tuning
- [ ] Model evaluation, versioning, promotion, rollback
- [ ] Conversation-source ingestion and continuous learning
- [ ] Windows desktop integration

## Next order

1. Persistent local consent ledger and revocation enforcement.
2. Recording service with device selection and explicit start/stop.
3. Dataset review states and provenance metadata.
4. Model-engine adapter and reproducible baseline TTS experiment.
5. Real identity proofing integration before exposing training.
6. Desktop UI after core contracts stabilize.

## Safety invariants

- No training registration without an active matching consent grant.
- Consent scopes are never inherited across purposes.
- Identity verification is not implemented by this package.
- Audio stays local; registration hashes but does not upload it.
- Unreviewed third-party speech must not enter a training set.
