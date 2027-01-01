# 自分の声を学習させる

録音から、自分の声で日本語を読み上げるモデルを作るまでの手順です。録音・学習・合成はすべて手元の PC で行います。

> 現状: 本物の学習エンジンで、取り込みから学習・聞き比べ・発声までが動くことを Linux の CPU で確認しました（合成音声 16 件、20 ステップの短い試験）。実際の声での品質、GPU での動作、Windows 実機とマイクは未検証です。

## 全体の流れ

```mermaid
flowchart LR
    A[同意] --> B[録音 / 取り込み]
    B --> C[確認・承認]
    C --> D[学習]
    D --> E[候補モデル]
    E --> F[伏せて聞き比べ]
    F -->|学習後が多く選ばれた| G[採用]
    F -->|選ばれなかった| B
    G --> H[発声]
```

## 必要なもの

- Python 3.11 以上（MyVoice 本体）
- [uv](https://docs.astral.sh/uv/) と Git（学習エンジンの導入に使用）
- FFmpeg の共有ライブラリ版（学習エンジンが WAV の読み込みに使用）
- 空き容量 20 GB 程度（目安。モデル本体だけで約 5 GB）
- NVIDIA の GPU を推奨。必要な GPU メモリ量は未測定です

## セットアップ（Windows / PowerShell）

1. MyVoice を入れます。

       cd myvoice
       py -m venv .venv
       .\.venv\Scripts\Activate.ps1
       python -m pip install -e ".[audio]"

2. 学習エンジンを、このリポジトリの外に入れます。動作対象の版に固定するため、`checkout` を省かないでください。

       winget install Gyan.FFmpeg.Shared
       git clone https://github.com/Aratako/Irodori-TTS.git C:\Irodori-TTS
       cd C:\Irodori-TTS
       git checkout ee0d11b343646317a147f5ffc7afc01452ed309b
       uv sync --extra cu128

3. エンジンを登録し、公開モデルを取得します。

       myvoice engine setup C:\Irodori-TTS
       myvoice engine fetch
       myvoice engine check

## 使い方

1. 学習に同意します。本人確認の機能はまだ無いため、自己申告として記録されます。

       myvoice consent grant

2. 声を集めます。どちらか、または両方を使えます。300 秒以上を推奨します。

       myvoice record                 # 表示された文章を読む（424 + 9 文を収録）
       myvoice import C:\my-wav        # 録音済みの WAV と、同じ名前の .txt（台詞）

   取り込んだ録音は確認が必要です。台詞が音声と違うと、読み間違いをそのまま覚えてしまうためです。

       myvoice review

3. 学習します。Ctrl+C で中断できます。

       myvoice train                  # --preset quick / standard / thorough
       myvoice models                 # モデル名を確認

   中断や停電で止まった学習は、最後の保存時点から続けられます。保存は全体の 1 割ごとです。途中で録音や台詞を変えた場合は、新しく学習してください。

       myvoice train --resume <実行名>

   GPU メモリが足りないときは `--batch-size 1` を付けます。

4. 聞き比べて採用します。A と B のどちらが学習後かは伏せて表示されます。

       myvoice compare <モデル名>
       myvoice judge <モデル名>
       myvoice promote <モデル名>

   `compare` では声の類似度と読み誤り率も測ります。先入観を避けるため、結果は `judge` で選び終えた後に表示します。採用の合否には使いません。

   以前のモデルに戻すときも `promote` を使います。

5. 声を出します。

       myvoice speak "こんにちは。" --output hello.wav

## 用語

| 用語 | 意味 |
|---|---|
| LoRA | 元のモデルは変えず、小さな差分だけを学習する方式です。少ない録音でも崩れにくく、保存する量も小さく済みます |
| loss | 予測の外れ具合です。検証 loss は学習に使っていない録音で測った値です。録音が少ないと偶然で大きく揺れるため目安に留め、採用は聞き比べで決めます |
| 類似度 | 声の特徴を数値にして比べた近さです。1 に近いほど本人に近い値です。本人の録音同士の値を満点の目安にします |
| 読み誤り率 | 合成した音声を音声認識にかけ、元の文章と違った文字の割合です。漢字とかなの表記の違いも誤りに数えるため、比較元との差で見ます |
| ステップ | モデルを1回更新する単位です。増やすほど良いとは限りません |

## データの置き場所

既定は `~/myvoice-data` です。環境変数 `MYVOICE_HOME`（任意）か `--home` で変更できます。

| 場所 | 内容 |
|---|---|
| `consent.sqlite3` / `dataset.sqlite3` / `training.sqlite3` | 同意、録音、学習とモデルの記録 |
| `recordings/` | `myvoice record` で録った音声 |
| `runs/<実行名>/` | 使った録音の一覧、ログ、学習結果、聞き比べ用の音声 |

取り込んだ WAV は元の場所を参照します。移動や編集をすると学習の対象から外れます。

## 安全のための動作

- 同意は学習の開始前・実行中・終了時と、発声のたびに確認します。学習中に撤回すると処理を止めます。
- `myvoice consent revoke` で学習と発声が止まります。この時点ではファイルを削除しません。
- 合成音声には電子透かしが入ります。入れられなかった音声は破棄します。
- 音声を扱う間、エンジンはモデル配布サイトへ接続しない設定で動きます。

## 撤回後にデータを消す

削除は元に戻せません。先に控えを取ってください。

1. 残したいものがあれば、データの保存先（既定は `~/myvoice-data`）を丸ごと別の場所へコピーします。
2. 撤回してから削除します。対象の一覧を確認し、「削除」と入力するまで何も消えません。

       myvoice consent revoke
       myvoice delete-data

録音中の強制終了などで登録されずに残った WAV も、確認のうえで消せます。

消えるのは撤回済みの録音、台詞、学習データ、モデル、聞き比べ用の音声です。取り込み元の WAV、`speak` で保存した音声、ご自身で取った控えは残ります。同意と学習を行った記録（日時と設定）も残ります。

## 使用している外部の成果物

| 名前 | ライセンス | 用途 |
|---|---|---|
| [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) / [v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | MIT（なりすまし禁止などの倫理条項あり） | 学習と合成。同梱はしていません |
| [WavLM](https://huggingface.co/microsoft/wavlm-base-plus-sv) | [配布元の条件](https://github.com/microsoft/UniSpeech/blob/main/LICENSE) | 声の類似度の測定。同梱はしていません |
| [Whisper small](https://huggingface.co/openai/whisper-small) | Apache-2.0 | 読み誤り率の測定。同梱はしていません |
| [ITA コーパス](https://github.com/mmorise/ita-corpus) | パブリックドメイン | 収録文。同梱しています |
