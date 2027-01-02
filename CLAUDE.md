# Voice 開発ガイド

作業前に必ず読む: `docs/decisions.md`、`.worklog/` の最新分（手元のみ。git 管理外）。

- 応答・ドキュメントは日本語のです・ます調。太字のアスタリスクは使わない。コードとコード内コメントは英語。
- 一度読んだファイルを読み直さない。決定はその場で `docs/decisions.md` に追記する。

## 構成

- `docs/PRODUCT_DESIGN.md`: 製品全体の設計。未実装の内容を含む。
- `docs/TRAINING.md`: 収録から学習・発声までの使い方と仕組み。
- `docs/MYVOICE_IMPLEMENTATION_STATUS.md`: 実装済み・未検証の一覧。機能を足したら更新する。
- `myvoice/`: Python パッケージ。標準ライブラリだけで動く状態を保つ（マイクのみ任意依存）。
- `myvoice/src/myvoice/`: `cli.py` はコマンドの定義、`guided.py` は 2 段階の流れ（`start` と `improve`）、`steps.py` は両方が使う対話の手順、`workspace.py` はデータの置き場所。
- `myvoice/src/myvoice/training/`: 学習。エンジン固有の処理は `irodori.py` だけに置く。

## 守ること

- 音声を学習・合成に使う経路は、実行の直前に必ず `ConsentLedger` で同意を確認する。
- 音声・台詞・モデルを git に入れない。外部へ送信しない。
- 学習エンジンの依存ライブラリを `myvoice` に持ち込まない。別の仮想環境で子プロセスとして動かす。
- エンジンの対応コミットを上げるときは、下の照合テストを通す。

## テスト

    cd myvoice
    python -m pip install -e ".[dev]"
    pytest
    # エンジンのオプションとの照合（エンジンのソースだけで動く。依存の導入は不要）
    IRODORI_TTS_DIR=/path/to/Irodori-TTS pytest -k real_engine
    # エンジンの環境（.venv）も入っていれば、測定用スクリプトの試験も動く。無ければスキップされる
