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

## Design

製品ビジョン、機能要件、アーキテクチャ、データモデル、セキュリティ、評価基準、開発ロードマップは [docs/PRODUCT_DESIGN.md](docs/PRODUCT_DESIGN.md) を参照。

> このリポジトリは初期設計段階です。設計書に記載された機能は、実装・検証されるまで実装済みとはみなしません。
