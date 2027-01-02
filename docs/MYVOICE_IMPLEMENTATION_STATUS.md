# MyVoice Implementation Status

Updated: 2027-01-02 (JST)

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
- [x] Real engine run of the two-stage flow on Linux CPU: `start` continuing a stopped run and adopting the base voice, then `improve` on 19 imported clips (117 s, 8 steps) with an interrupted and resumed listening comparison, the switch, and synthesis with the new voice. Recordings were imported, not taken with a microphone
- [x] Resuming a stopped run from its last complete checkpoint (verified with the real engine on CPU)
- [x] Deletion of recordings, transcripts, training data and models after revocation
- [x] Objective measurements of a comparison: speaker similarity and speech recognition error rate (run with the real models on two sentence pairs; too few to judge quality)
- [x] Two-stage flow: `myvoice start` records a spoken consent statement and creates the base voice; `myvoice improve` adds recordings, retrains on everything and switches only after a won blind comparison
- [x] `myvoice status`: current state and the next command
- [x] Consent is read from the ledger alone; revoking withdraws every grant in force; only one consent dialogue can run at a time
- [x] Takes that fail or cannot be registered leave no audio file; a failed take can be repeated on the spot
- [x] Interrupted rounds continue where they stopped: training from its checkpoint, listening from the first open pair, switching without asking again
- [x] Deletion never removes more than was confirmed, per category (file and metadata, or metadata only)
- [x] Data folders of the earlier version (consent named in the settings file) are taken over: a withdrawal made there stays in force
- [x] Consent is checked once more when synthesized speech is complete, during imports, and before a comparison is judged
- [x] A recording that cannot start (no microphone, wrong device number, missing audio library) ends the command with advice and leaves no file (checked with the real audio library on Linux without a microphone; a device that opens but does not start only with a stand-in)
- [x] `status`, `start` and `improve` notice work that is running in another window; a stopped run is named before pending reviews
- [x] `myvoice recordings` names why a recording is left out of training
- [x] A round trains again when recordings or transcripts changed, counts its recording target from the last training, and a first voice made step by step is adopted by `start`
- [x] The next attempt after a stopped training takes over its settings, also when the recordings changed in between; exceptions are options given again and a device on which nothing was saved
- [x] A round left before its recording target asks before training; once every prompt is read, importing is suggested
- [x] A voice whose recordings were moved is reported as such, with the way to get it back
- [x] `judge` and `promote` refuse a comparison made with a voice that is no longer in use, before anything is asked
- [x] Findings about a recording (level, clipping, silence) are shown in plain Japanese

## Not implemented / not verified

- [ ] Voice quality after training, GPU operation, GPU memory use and duration
- [ ] Training defaults (steps, learning rate, minimum recording length) on a real voice
- [ ] Pass marks for the objective measurements; they are informative only

- [ ] Test suite execution in a Python 3.11+ Windows environment
- [ ] Physical microphone and device compatibility testing on Windows
- [ ] Real identity verification and liveness detection
- [ ] Consent UI beyond the command line
- [ ] Spoken consent: the statement is recorded and confirmed by the owner, but not checked by speech recognition or speaker verification
- [ ] VAD, diarization, transcription, forced alignment, denoising
- [ ] Production-grade phoneme and prosody coverage analysis
- [ ] Conversation-source ingestion
- [ ] Moving the data folder: recordings are stored with absolute paths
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
