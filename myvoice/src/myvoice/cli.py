"""Command line for the whole path from consent and recording to a trained voice."""
from __future__ import annotations

import argparse
import codecs
import os
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from .capture import RecordingController, RecordingError, create_windows_recorder, list_input_devices
from .consent import ConsentError, ConsentScope, issue_grant
from .dataset import ReviewStatus, digest_file, normalize_transcript, verify_asset_audio
from .erasure import DataEraser
from .guided import ROUND_TARGET_SECONDS, improve, start, status, training_config
from .prompts import PROMPT_BANK  # noqa: F401  (part of this module's interface)
from .steps import (exclusion_label, microphone_unavailable, record_session, recording_lock,
                    recordings_missing, require_engine, run_compare, run_judge, run_training)
from .training.config import PRESETS, TrainingConfig
from .training.engine import EngineError
from .training.lock import TrainingInProgress
from .training.service import ModelDataMissing, RecordingsMissing
from .training.store import ModelStatus
from .workspace import POLICY_VERSION, REVIEWER, SUBJECT_ID, CommandError, Workspace, register_recording
from .workspace import ask as _ask


# consent

def consent_grant(workspace: Workspace, args: argparse.Namespace) -> None:
    # The lock keeps a second dialogue, here or in "myvoice start", from issuing another consent.
    with recording_lock(workspace):
        if workspace.active_grant_id():
            raise CommandError("同意は既に有効です。")
        print("自分の声を、この PC の中で音声モデルの学習に使うことへの同意です。\n"
              "録音とモデルは外部へ送信しません。同意は myvoice consent revoke でいつでも撤回できます。\n"
              "本人確認の機能は未実装のため、以下は自己申告として記録します。")
        if _ask("収録するのは自分自身の声ですか？ [y/n]: ", "yn") != "y":
            raise CommandError("本人以外の声は学習できません。")
        if _ask("上記の目的での学習に同意しますか？ [y/n]: ", "yn") != "y":
            raise CommandError("同意が無いため、中止しました。")
        workspace.ledger.issue(issue_grant(
            subject_id=SUBJECT_ID, scopes={ConsentScope.BASE_VOICE_TRAINING}, identity_verified=True,
            explicitly_approved=True, policy_version=POLICY_VERSION))
    print("同意を記録しました。")


def consent_revoke(workspace: Workspace, args: argparse.Namespace) -> None:
    workspace.grant_id()
    if _ask("撤回すると、この同意で集めた録音の学習と、そこから作ったモデルの発声が止まります。"
            "元に戻せません。撤回しますか？ [y/n]: ", "yn") != "y":
        print("撤回しませんでした。")
        return
    workspace.revoke_consent()
    print(f"撤回しました。ファイルは削除していません。保存場所: {workspace.home}\n"
          "録音とモデルも消す場合は、必要な控えを取ってから myvoice delete-data を実行してください。")


def delete_data(workspace: Workspace, args: argparse.Namespace) -> None:
    eraser = DataEraser(registry=workspace.registry, store=workspace.store,
                        recordings_dir=workspace.home / "recordings", runs_dir=workspace.home / "runs",
                        recording_lock=workspace.home / "recording.lock")
    plan = eraser.plan()
    if plan.empty:
        print("削除の対象はありません。対象になるのは、同意を撤回した録音とそのモデル、登録前に残された録音だけです。")
        return
    print(f"控えの取り方: 次のフォルダーを丸ごと別の場所へコピーしてください。\n  {workspace.home}\n"
          "\n削除するもの（元に戻せません）:")
    for path in dict.fromkeys(asset.local_path for asset in plan.recordings):
        print(f"  録音 {path}")
    for path in plan.unregistered:
        print(f"  未登録の録音 {path}")
    for run_id in plan.run_ids:
        print(f"  学習データとモデル {workspace.home / 'runs' / run_id}")
    if plan.external:
        print("登録情報だけを消し、ファイルは残すもの（取り込み元、または有効な同意で使用中）:")
        for path in dict.fromkeys(asset.local_path for asset in plan.external):
            print(f"  {path}")
    print("speak で保存した音声と、ご自身で取った控えは対象外です。")
    if _ask("必要な控えは取りましたか？（不要な場合も y） [y/n]: ", "yn") != "y" or \
            input("削除するには「削除」と入力してください: ").strip() != "削除":
        print("削除しませんでした。")
        return
    done = eraser.erase(plan)
    print(f"削除しました: 録音 {len(done.recordings) + len(done.unregistered)} 件、登録情報のみ {len(done.external)} 件、"
          f"学習 {len(done.run_ids)} 件")
    if done.targets != plan.targets:
        print("一覧を表示した後に状態が変わったため、確認した内容の一部は消していません。"
              "もう一度 myvoice delete-data を実行すると、いまの対象を確認できます。")


# recordings

def record(workspace: Workspace, args: argparse.Namespace,
           recorder: RecordingController | None = None) -> None:
    with recording_lock(workspace):
        record_session(workspace, recorder or create_windows_recorder(), sample_rate=args.sample_rate,
                       device=args.mic)


def devices(workspace: Workspace, args: argparse.Namespace) -> None:
    try:
        found = list_input_devices()
    except RecordingError as exc:
        raise microphone_unavailable(exc) from exc
    if not found:
        print("録音に使えるマイクが見つかりません。マイクの接続を確かめてください。")
    for device in found:
        print(f"{device.index}: {device.name}")


def import_audio(workspace: Workspace, args: argparse.Namespace) -> None:
    source = Path(args.path).expanduser()
    files = sorted(source.glob("*.wav")) if source.is_dir() else [source]
    if not files:
        raise CommandError(f"WAV ファイルがありません: {source}")
    if args.text and len(files) != 1:
        raise CommandError("--text は WAV を1つだけ取り込むときに使えます。")
    grant_id = workspace.grant_id()
    imported = 0
    for path in files:
        try:
            imported += _import_one(workspace, path, args.text, grant_id)
        except ConsentError:
            raise  # Withdrawn meanwhile: nothing more may be registered.
        except (ValueError, OSError) as exc:
            print(f"{path.stem}: 取り込めませんでした: {exc}")
    print(f"{imported} 件を取り込みました。学習に使うには myvoice review で確認してください。")


def _read_text(path: Path) -> str:
    """Read a transcript saved by a Windows editor: UTF-8, UTF-16, or the legacy Japanese code page."""
    data = path.read_bytes()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("cp932")  # A wrong guess shows up in the review that every import needs.
    except UnicodeDecodeError:
        raise ValueError(f"{path.name} を UTF-8 で保存し直してください") from None


def _import_one(workspace: Workspace, path: Path, text: str | None, grant_id: str) -> bool:
    """Register one WAV under the current consent. Returns False if its audio is already there."""
    registry = workspace.registry
    sidecar = path.with_suffix(".txt")
    text = text or (_read_text(sidecar) if sidecar.exists() else None)
    digest = digest_file(path)
    assets = registry.list_assets()
    same = next((a for a in assets if a.consent_grant_id == grant_id and a.sha256 == digest), None)
    if same is not None:
        notes = ""
        try:
            verify_asset_audio(same)
        except (FileNotFoundError, ValueError):  # Moved, or other audio stands in its place now.
            registry.relocate(same.asset_id, path)
            notes += " ファイルの場所を更新しました。"
        if text and not same.transcript:
            registry.set_transcript(same.asset_id, text)
            notes += " 台詞を設定しました。"
        elif text and normalize_transcript(text) != same.transcript:
            # Not applied: the registered text may be the corrected one.
            notes += (f"\n  台詞が登録済みの内容と違います（登録は変えていません）。新しい台詞にするには "
                      f"myvoice set-text \"{same.asset_id}\" \"…\" の後、myvoice review で確認してください。")
        print(f"{path.stem}: 同じ音声が {same.asset_id} として登録済みです。{notes}")
        return False
    known = {asset.asset_id for asset in assets}
    asset_id = path.stem
    if asset_id in known:
        # The name is taken by other audio, or by the same file under a revoked consent,
        # whose recordings stay unusable.
        asset_id = f"{path.stem}-{digest[:8]}"
        if asset_id in known:
            asset_id = f"{asset_id}-{grant_id[:8]}"
    register_recording(workspace, path, asset_id, text, label=f"{path.stem}: ")
    print(f"{path.stem}: 取り込みました{'' if asset_id == path.stem else f'（登録名 {asset_id}）'}。"
          f"{'' if text else '（台詞が未設定です）'}")
    return True


_REVIEW_LABELS = {ReviewStatus.PENDING: "確認待ち", ReviewStatus.APPROVED: "承認済み",
                  ReviewStatus.REJECTED: "却下済み"}


def list_recordings(workspace: Workspace, args: argparse.Namespace) -> None:
    assets = workspace.registry.list_assets()
    excluded = workspace.selection().excluded
    for asset in assets:
        print(f"{asset.asset_id}\t{asset.review_status.value}\t{asset.duration_seconds:.1f}s\t"
              f"{asset.transcript or '（台詞なし）'}"
              + (f"\t学習の対象外: {exclusion_label(excluded[asset.asset_id])}"
                 if asset.asset_id in excluded else ""))
    approved = [a for a in assets if a.review_status is ReviewStatus.APPROVED]
    print(f"合計 {len(assets)} 件、承認済み {len(approved)} 件 "
          f"{sum(a.duration_seconds for a in approved):.0f} 秒")


def set_text(workspace: Workspace, args: argparse.Namespace) -> None:
    asset = workspace.registry.set_transcript(args.asset_id, args.text)
    if asset.review_status is ReviewStatus.PENDING:
        print("台詞を保存しました。未確認の状態なので、myvoice review で確認してください。")
    else:
        print(f"台詞は同じ内容のため、変更していません（状態: {_REVIEW_LABELS[asset.review_status]}）。"
              f"承認や却下をやり直すには myvoice review \"{asset.asset_id}\" を実行してください。")


def review(workspace: Workspace, args: argparse.Namespace) -> None:
    registry = workspace.registry
    # Naming a recording is how a mistaken decision is corrected. Nothing changes until a
    # new decision is entered.
    assets = [registry.get(args.asset_id)] if args.asset_id else workspace.pending_review()
    for asset in assets:
        while True:
            asset = registry.get(asset.asset_id)
            print(f"\n{asset.asset_id}\n  音声: {asset.local_path}\n  台詞: {asset.transcript or '（未設定）'}")
            if asset.review_status is not ReviewStatus.PENDING:
                print(f"  現在の状態: {_REVIEW_LABELS[asset.review_status]}")
            action = _ask("a=承認 r=却下 e=台詞を直す s=後で q=終了: ", "aresq")
            if action == "e":
                if text := input("台詞: ").strip():
                    registry.set_transcript(asset.asset_id, text)
                continue
            if action == "a" and not asset.transcript:
                print("台詞が無いと学習に使えません。e で入力してください。")
                continue
            break
        if action == "q":
            return
        decision = {"a": ReviewStatus.APPROVED, "r": ReviewStatus.REJECTED}.get(action)
        if decision is not None and decision is not asset.review_status:
            registry.review(asset.asset_id, approve=action == "a", reviewer=REVIEWER, redo=True)
    print("確認待ちの録音はありません。" if not workspace.pending_review() else "終了しました。")


# engine and training

def engine_setup(workspace: Workspace, args: argparse.Namespace) -> None:
    directory = Path(args.directory).expanduser().resolve()
    if not (directory / "train.py").is_file():
        raise CommandError(f"Irodori-TTS のフォルダーではありません: {directory}")
    workspace.update_settings(engine_dir=str(directory))
    engine_check(workspace, args)


def engine_fetch(workspace: Workspace, args: argparse.Namespace) -> None:
    print("公開モデルをダウンロードしています（約 5 GB）。録音は送信しません。")
    path = workspace.engine().fetch(workspace.home / "engine-fetch.log")
    workspace.update_settings(base_checkpoint=str(path))
    print(f"保存しました: {path}")


def engine_check(workspace: Workspace, args: argparse.Namespace) -> None:
    engine = workspace.engine()
    problems = engine.problems()
    if not problems and (problem := engine.audio_problem()):
        problems = [problem + "\nFFmpeg を入れた直後は、新しい PowerShell の窓を開いてから実行してください。"]
    print("学習エンジンは使用できます。" if not problems else "未完了の項目:\n- " + "\n- ".join(problems))


def train(workspace: Workspace, args: argparse.Namespace) -> None:
    if args.resume:
        print("開始時と同じ録音と設定で続けます。--steps などの指定は使いません。")
    model = run_training(workspace, training_config(args), resume=args.resume)
    print(f"候補モデルを登録しました: {model.model_id}\n"
          f"次は myvoice compare {model.model_id} で聞き比べ用の音声を作ってください。")


def list_models(workspace: Workspace, args: argparse.Namespace) -> None:
    for run in workspace.store.runs():
        reason = f"\t{run.detail.splitlines()[0]}" if run.detail else ""
        print(f"run\t{run.run_id}\t{run.status.value}\tsteps={run.config['max_steps']}{reason}")
    for model in workspace.store.models():
        loss = "-" if model.validation_loss is None else f"{model.validation_loss:.4f}"
        print(f"model\t{model.model_id}\t{model.status.value}\tvalidation_loss={loss}")


def compare(workspace: Workspace, args: argparse.Namespace) -> None:
    run_compare(workspace, args.model_id, device=args.device)
    print(f"次は myvoice judge {args.model_id} で聞き比べてください。")


def _require_current_comparison(workspace: Workspace, model_id: str) -> None:
    """Stop before a decision that cannot count: the voice in use changed after the comparison."""
    service, model = workspace.service(), workspace.store.model(model_id)
    service.require_consent(model)
    compared_with = {pair.baseline for pair in workspace.store.pairs(model_id)}
    if model.status is ModelStatus.CANDIDATE and compared_with and \
            compared_with != {service.baseline_name(SUBJECT_ID)}:
        lost = service.current_model(SUBJECT_ID)
        if lost and compared_with == {lost.model_id}:
            # It did not change, it only cannot be heard: the votes count again once it can.
            raise CommandError(f"{recordings_missing(lost.model_id)}この聞き比べも、そのまま続けられます。\n"
                               f"録音が残っていないときは、myvoice compare {model_id} で学習前の声と比べ直せます。")
        raise CommandError("この聞き比べの後で、使用中の声が変わっています。"
                           f"myvoice compare {model_id} から、もう一度行ってください。")


def judge(workspace: Workspace, args: argparse.Namespace) -> None:
    _require_current_comparison(workspace, args.model_id)
    won = run_judge(workspace, args.model_id)
    if workspace.store.model(args.model_id).status is ModelStatus.CANDIDATE:
        print(f"\n次は myvoice promote {args.model_id} で、この声に切り替えられます。" if won else
              "\n学習後の声が多く選ばれなかったため、この声には切り替えられません。"
              "録音を足して学習し直すと、もう一度比べられます。")


def promote(workspace: Workspace, args: argparse.Namespace) -> None:
    _require_current_comparison(workspace, args.model_id)
    in_use = workspace.store.model(args.model_id).status is ModelStatus.PROMOTED
    model = workspace.service().promote(args.model_id)  # Checks the consent in either case.
    print(f"既に使用中のモデルです: {model.model_id}" if in_use else f"使用するモデルを切り替えました: {model.model_id}")


def speak(workspace: Workspace, args: argparse.Namespace) -> None:
    service = workspace.service()
    model = workspace.store.model(args.model) if args.model else service.current_model(SUBJECT_ID)
    if model is None:
        workspace.grant_id()  # Says so if the reason is a missing or withdrawn consent.
        raise CommandError("使用中の声がまだありません。myvoice start でベースの声を作ってください。")
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise CommandError(f"{output} は既にあります。上書きはしません。--output に別の名前を指定してください。")
    require_engine(service)
    service.speak(model, args.text, output, seed=args.seed, device=args.device)
    print(f"保存しました: {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="myvoice", description="自分の声の収録・学習・比較・発声")
    parser.add_argument("--home", type=Path, default=os.environ.get("MYVOICE_HOME", "~/myvoice-data"),
                        help="データの保存先（既定: 環境変数 MYVOICE_HOME、無ければ ~/myvoice-data）")
    commands = parser.add_subparsers(required=True, metavar="コマンド")

    def add(group, name: str, handler, text: str) -> argparse.ArgumentParser:
        command = group.add_parser(name, help=text, description=text)
        command.set_defaults(handler=handler)
        return command

    device_help = "計算に使う装置（例: cuda, cpu）。省略時は自動"

    def compute_device(value: str) -> str:
        if value.isdigit():  # A microphone number given the way "record" once took it.
            raise argparse.ArgumentTypeError(
                "計算に使う装置（cuda, cpu など）を指定してください。マイクの番号は --mic で指定します。")
        return value

    def add_training_options(command: argparse.ArgumentParser) -> None:
        # Without defaults here, "start" and "improve" can tell what was asked for from what a
        # stopped training brings along.
        command.add_argument("--preset", choices=PRESETS, help="学習の長さ（既定: standard）")
        command.add_argument("--steps", type=int, help="学習の回数。指定すると preset より優先")
        command.add_argument("--batch-size", type=int,
                             help=f"一度に扱う録音の数（既定: {TrainingConfig().batch_size}）。GPU のメモリ不足のときは 1")
        command.add_argument("--seed", type=int, help=f"乱数の種（既定: {TrainingConfig().seed}）")
        command.add_argument("--device", type=compute_device, help=device_help)

    for name, handler, text in (
            ("start", start, "最初の収録: 同意を記録し、ベースの声を作る"),
            ("improve", improve, "録音を足して学習し直し、聞き比べて良ければ切り替える")):
        command = add(commands, name, handler, text)
        command.add_argument("--mic", type=int, help="マイクの番号（myvoice devices で確認）")
        command.add_argument("--sample-rate", type=int, default=48000)
        add_training_options(command)
        if name == "improve":
            command.add_argument("--seconds", type=float, default=ROUND_TARGET_SECONDS,
                                 help="今回足す録音の目安（秒）")
            command.add_argument("--no-record", action="store_true",
                                 help="録音せず、取り込み済みの録音で学習する")
    add(commands, "status", status, "現在の状態と、次にやることを表示する")

    consent = commands.add_parser("consent", help="学習への同意と撤回").add_subparsers(required=True)
    add(consent, "grant", consent_grant, "録音せずに同意する（録音済みの WAV だけを使う場合）")
    add(consent, "revoke", consent_revoke, "同意を撤回する")

    add(commands, "delete-data", delete_data, "撤回済みの録音とモデルを削除する")
    add(commands, "devices", devices, "マイクの一覧を表示する")
    command = add(commands, "record", record, "文章を見ながら録音する")
    command.add_argument("--mic", "--device", dest="mic", type=int,
                         help="マイクの番号（myvoice devices で確認）。--device は以前の書き方")
    command.add_argument("--sample-rate", type=int, default=48000)
    command = add(commands, "import", import_audio, "録音済みの WAV を取り込む")
    command.add_argument("path", help="WAV ファイル、または WAV と同名の .txt が入ったフォルダー")
    command.add_argument("--text", help="話している内容")
    add(commands, "recordings", list_recordings, "録音の一覧を表示する")
    command = add(commands, "set-text", set_text, "録音の台詞を設定・訂正する")
    command.add_argument("asset_id")
    command.add_argument("text")
    command = add(commands, "review", review, "取り込んだ録音を確認して承認する")
    command.add_argument("asset_id", nargs="?", help="承認や却下をやり直す録音の名前（myvoice recordings で確認）")

    engine = commands.add_parser("engine", help="学習エンジンの設定").add_subparsers(required=True)
    command = add(engine, "setup", engine_setup, "Irodori-TTS のフォルダーを登録する")
    command.add_argument("directory")
    add(engine, "fetch", engine_fetch, "公開モデルをダウンロードする")
    add(engine, "check", engine_check, "使用できる状態か確認する")

    command = add(commands, "train", train, "承認済みの録音で学習する")
    command.add_argument("--resume", metavar="実行名", help="止まった学習を続きから行う（myvoice models で確認）")
    add_training_options(command)
    add(commands, "models", list_models, "学習の履歴とモデルの一覧を表示する")
    for name, handler, text in (("compare", compare, "聞き比べ用の音声を作る"),
                                ("judge", judge, "聞き比べて結果を記録する"),
                                ("promote", promote, "使用するモデルにする（以前のモデルに戻すときも同じ）")):
        command = add(commands, name, handler, text)
        command.add_argument("model_id")
        if name == "compare":
            command.add_argument("--device", type=compute_device, help=device_help)
    command = add(commands, "speak", speak, "学習した声で WAV を作る")
    command.add_argument("text")
    command.add_argument("--output", required=True, help="保存先の WAV（上書きはしない）")
    command.add_argument("--model", help="省略時は使用中のモデル")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--device", type=compute_device, help=device_help)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # Consoles without full Unicode must not crash.
    args = build_parser().parse_args(argv)
    try:
        args.handler(Workspace(Path(args.home)), args)
    except (KeyboardInterrupt, EOFError):
        print("\n中断しました。", file=sys.stderr)
        return 130
    except KeyError as exc:
        print(f"エラー: {exc.args[0]}", file=sys.stderr)
        return 1
    except TrainingInProgress:
        print("エラー: 学習・聞き比べ・録音・同意の手続き・削除のどれかが実行中です。終わってから、もう一度実行してください。",
              file=sys.stderr)
        return 1
    except ConsentError:
        print("エラー: この操作に必要な同意がありません（未取得、または撤回済み）。"
              "撤回した同意で集めた録音と、そこから作った声は、同意し直しても使えません。"
              "いまの状態は myvoice status で確認できます。", file=sys.stderr)
        return 1
    except ModelDataMissing as exc:
        print(f"エラー: このモデルの学習データが残っていないため、使えません（{exc.directory}）。"
              "myvoice models で、ほかのモデルを確認できます。", file=sys.stderr)
        return 1
    except RecordingsMissing as exc:
        print(f"エラー: {recordings_missing(exc.model_id)}"
              "録音が残っていないときは、myvoice status で次の手順を確認できます。", file=sys.stderr)
        return 1
    except (CommandError, EngineError, RecordingError, ValueError, OSError,
            sqlite3.Error) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
