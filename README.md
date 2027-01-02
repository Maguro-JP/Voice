# Voice

本人の声を学習・再現し、その声でタイピング発声、読み上げ、AI会話、台詞・演技、歌唱を実現する音声AIプラットフォーム。

## Products

- **MyVoice** — 本人確認と用途別承認を前提に、自分の声を収録・解析・学習・継続改善する。
- **AIVoice** — 承認済みの声モデルを使い、テキスト読み上げ、タイピング連動発声、AI会話、台詞・演技、歌唱を行う。
- **Voice Core** — 音声モデル、データセット、同意・権限、評価、ローカルAPI/SDKを共通管理する基盤。

## Principles

- Windows desktop first
- Local-first; cloud features are optional
- Explicit identity verification and purpose-specific consent before voice training/use
- Voice identity separated from emotion, delivery, and singing controls
- Continuous learning gated by provenance, quality evaluation, and approval
- Replaceable ASR/TTS/singing engines
- No third-party voice training without appropriate consent

## Getting started

声の収録・学習・聞き比べ・発声を行うコマンド `myvoice` を利用できます。最初の収録で同意とベースの声を作り（`myvoice start`）、その後は録音を足して精度を上げていきます（`myvoice improve`）。手順は [docs/TRAINING.md](docs/TRAINING.md)、実装と検証の状況は [docs/MYVOICE_IMPLEMENTATION_STATUS.md](docs/MYVOICE_IMPLEMENTATION_STATUS.md) を参照してください。

## Design

製品ビジョン、機能要件、アーキテクチャ、データモデル、セキュリティ、評価基準、開発ロードマップは [docs/PRODUCT_DESIGN.md](docs/PRODUCT_DESIGN.md) を参照。

> AIVoice とデスクトップ画面は設計段階です。MyVoice の学習機能は、実際の声での検証がまだ済んでいません。設計書に記載された機能は、実装・検証されるまで実装済みとはみなしません。
