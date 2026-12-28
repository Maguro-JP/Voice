# MyVoice — Foundation

MyVoice builds and improves the owner's own voice profile. This foundation
provides purpose-scoped consent gates, a persistent SQLite consent ledger,
adaptive Japanese recording prompts, PCM WAV preflight analysis, and local
dataset metadata registration.

## Development

Requires Python 3.11+. From this directory:

    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -e ".[dev]"
    pytest

## Consent and data boundaries

- Consent grants and issue/revocation events are stored in a local SQLite database.
- A grant must be checked against the ledger at the time it is used; an in-memory
  grant object alone is not proof that consent remains active.
- No audio is uploaded; dataset registration stores a local path and SHA-256 only.
- Identity verification is an integration boundary, not implemented here.
  The current boolean attestation is a development stub. Production UI must
  not let an arbitrary user self-assert it.
- The ledger stores consent metadata only, not audio or identity documents.
- No production voice model, microphone GUI, or training pipeline exists yet.
