# MyVoice — Foundation

MyVoice builds and improves the owner's own voice profile. This foundation
provides purpose-scoped consent gates, adaptive Japanese recording prompts,
PCM WAV preflight analysis, and local dataset metadata registration.

## Development

Requires Python 3.11+. From this directory:

    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -e ".[dev]"
    pytest

## Current boundaries

- No audio is uploaded; registration stores a local path and SHA-256 only.
- Identity verification is an integration boundary, not implemented here.
- The consent API requires a verified-identity attestation and explicit approval.
  Production UI must not let an arbitrary user self-assert that attestation.
- No production voice model, microphone GUI, or training pipeline exists yet.
