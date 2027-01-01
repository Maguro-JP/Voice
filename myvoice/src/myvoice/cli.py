"""Command line for the whole path from consent and recording to a trained voice."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from .audio_quality import inspect_wav
from .capture import RecordingController, RecordingError, create_windows_recorder, list_input_devices
from .consent import ConsentScope, issue_grant
from .dataset import DatasetAsset, DatasetRegistry, ReviewStatus
from .erasure import DataEraser
from .ledger import ConsentLedger
from .prompts import PROMPT_BANK, select_next_prompt
from .training.config import PRESETS, TrainingConfig
from .training.engine import EngineError, Progress
from .training.irodori import IrodoriEngine
from .training.lock import TrainingInProgress
from .training.service import TrainingService
from .training.snapshot import RECOMMENDED_TRAINING_SECONDS, DatasetSnapshot
from .training.store import TrainingStore, Vote

SUBJECT_ID = "owner"  # This tool manages exactly one voice: its owner's.
POLICY_VERSION = "local-self-attested-v1"
REVIEWER = "owner"


class CommandError(Exception):
    """A problem the user can solve; shown without a traceback."""


class Workspace:
    """All local data under one directory."""

    def __init__(self, home: Path):
        self.home = home.expanduser().resolve()
        self.ledger = ConsentLedger(self.home / "consent.sqlite3")
        self.registry = DatasetRegistry(self.home / "dataset.sqlite3", self.ledger)
        self.store = TrainingStore(self.home / "training.sqlite3")
        self._settings = self.home / "settings.json"

    def settings(self) -> dict:
        return json.loads(self._settings.read_text(encoding="utf-8")) if self._settings.exists() else {}

    def update_settings(self, **values: str) -> None:
        merged = self.settings() | values
        self._settings.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    def grant_id(self) -> str:
        grant_id = self.settings().get("grant_id")
        if not grant_id:
            raise CommandError("学習への同意がまだありません。先に myvoice consent grant を実行してください。")
        self.ledger.require(grant_id, ConsentScope.BASE_VOICE_TRAINING)
        return grant_id

    def engine(self) -> IrodoriEngine:
        settings = self.settings()
        if "engine_dir" not in settings:
            raise CommandError("学習エンジンが未設定です。myvoice engine setup <フォルダー> を実行してください。")
        return IrodoriEngine(settings["engine_dir"], settings.get("base_checkpoint"))

    def service(self) -> TrainingService:
        return TrainingService(registry=self.registry, store=self.store, engine=self.engine(),
                               runs_dir=self.home / "runs")


def _ask(question: str, choices: str) -> str:
    while True:
        answer = input(question).strip().lower()
        if len(answer) == 1 and answer in choices:
            return answer
        print(f"{' / '.join(choices)} のどれかを入力してください。")


def _register(workspace: Workspace, path: Path, asset_id: str, transcript: str | None) -> DatasetAsset:
    grant_id = workspace.grant_id()
    report = inspect_wav(path)
    for warning in report.warnings:
        print(f"  注意: {warning}")
    return workspace.registry.register(
        path, asset_id=asset_id, subject_id=SUBJECT_ID, duration_seconds=report.duration_seconds,
        sample_rate_hz=report.sample_rate_hz, consent_grant_id=grant_id, transcript=transcript)


# consent

def consent_grant(workspace: Workspace, args: argparse.Namespace) -> None:
    if workspace.settings().get("grant_id"):
        try:
            workspace.grant_id()
        except PermissionError:
            pass
        else:
            raise CommandError("同意は既に有効です。")
    print("自分の声を、この PC の中で音声モデルの学習に使うことへの同意です。\n"
          "録音とモデルは外部へ送信しません。同意は myvoice consent revoke でいつでも撤回できます。\n"
          "本人確認の機能は未実装のため、以下は自己申告として記録します。")
    if _ask("収録するのは自分自身の声ですか？ [y/n]: ", "yn") != "y":
        raise CommandError("本人以外の声は学習できません。")
    if _ask("上記の目的での学習に同意しますか？ [y/n]: ", "yn") != "y":
        raise CommandError("同意が無いため、中止しました。")
    grant = workspace.ledger.issue(issue_grant(
        subject_id=SUBJECT_ID, scopes={ConsentScope.BASE_VOICE_TRAINING}, identity_verified=True,
        explicitly_approved=True, policy_version=POLICY_VERSION))
    workspace.update_settings(grant_id=grant.grant_id)
    print("同意を記録しました。")


def consent_revoke(workspace: Workspace, args: argparse.Namespace) -> None:
    grant_id = workspace.grant_id()
    if _ask("撤回すると、この同意で集めた録音の学習と、そこから作ったモデルの発声が止まります。"
            "元に戻せません。撤回しますか？ [y/n]: ", "yn") != "y":
        print("撤回しませんでした。")
        return
    workspace.ledger.revoke(grant_id)
    print(f"撤回しました。ファイルは削除していません。保存場所: {workspace.home}\n"
          "録音とモデルも消す場合は、必要な控えを取ってから myvoice delete-data を実行してください。")


def delete_data(workspace: Workspace, args: argparse.Namespace) -> None:
    eraser = DataEraser(registry=workspace.registry, store=workspace.store,
                        recordings_dir=workspace.home / "recordings", runs_dir=workspace.home / "runs")
    plan = eraser.plan()
    if plan.empty:
        print("削除の対象はありません。対象になるのは、同意を撤回した録音とそのモデル、登録前に残された録音だけです。")
        return
    print(f"控えの取り方: 次のフォルダーを丸ごと別の場所へコピーしてください。\n  {workspace.home}\n"
          "\n削除するもの（元に戻せません）:")
    for asset in plan.recordings:
        print(f"  録音 {asset.local_path}")
    for path in plan.unregistered:
        print(f"  未登録の録音 {path}")
    for run_id in plan.run_ids:
        print(f"  学習データとモデル {workspace.home / 'runs' / run_id}")
    if plan.external:
        print("登録情報だけを消し、元のファイルは残すもの:")
        for asset in plan.external:
            print(f"  {asset.local_path}")
    print("speak で保存した音声と、ご自身で取った控えは対象外です。")
    if _ask("必要な控えは取りましたか？（不要な場合も y） [y/n]: ", "yn") != "y" or \
            input("削除するには「削除」と入力してください: ").strip() != "削除":
        print("削除しませんでした。")
        return
    eraser.erase(plan)
    print(f"削除しました: 録音 {len(plan.recordings) + len(plan.unregistered)} 件、登録情報のみ {len(plan.external)} 件、"
          f"学習 {len(plan.run_ids)} 件")


# recordings

def record(workspace: Workspace, args: argparse.Namespace,
           recorder: RecordingController | None = None) -> None:
    workspace.grant_id()
    recorder = recorder or create_windows_recorder()
    prompt_ids = {p.text: p.prompt_id for p in PROMPT_BANK}
    completed = {prompt_ids[a.transcript] for a in workspace.registry.list_assets()
                 if a.review_status is not ReviewStatus.REJECTED and a.transcript in prompt_ids}
    categories = {p.prompt_id: p.category for p in PROMPT_BANK}
    counts: dict[str, int] = {}
    for prompt_id in completed:
        counts[categories[prompt_id]] = counts.get(categories[prompt_id], 0) + 1
    saved = 0
    while prompt := select_next_prompt(completed, counts):
        print(f"\n[{len(completed) + 1}/{len(PROMPT_BANK)}] {prompt.text}")
        action = _ask("r=録音 s=飛ばす q=終了: ", "rsq")
        if action == "q":
            break
        if action == "r":
            asset_id = f"{prompt.prompt_id}-{datetime.now():%Y%m%d%H%M%S%f}"
            path = workspace.home / "recordings" / f"{asset_id}.wav"
            recorder.start(path, sample_rate_hz=args.sample_rate, device=args.device)
            try:
                input("録音中です。読み終えたら Enter を押してください。")
            except BaseException:
                recorder.cancel()
                raise
            result = recorder.stop()
            for warning in inspect_wav(path).warnings:
                print(f"  注意: {warning}")
            print(f"  {result.duration_seconds:.1f} 秒")
            try:
                accepted = _ask("文章どおりに読めましたか？ y=採用 n=録り直し: ", "yn") == "y"
            except BaseException:
                path.unlink()  # An unconfirmed take is discarded, as when recording is cancelled.
                raise
            if not accepted:
                path.unlink()
                continue
            _register(workspace, path, asset_id, prompt.text)
            workspace.registry.review(asset_id, approve=True, reviewer=REVIEWER,
                                      note="confirmed right after recording")
            saved += 1
        completed.add(prompt.prompt_id)
        counts[prompt.category] = counts.get(prompt.category, 0) + 1
    print(f"\n{saved} 件を保存しました。")


def devices(workspace: Workspace, args: argparse.Namespace) -> None:
    for device in list_input_devices():
        print(f"{device.index}: {device.name}")


def import_audio(workspace: Workspace, args: argparse.Namespace) -> None:
    source = Path(args.path).expanduser()
    files = sorted(source.glob("*.wav")) if source.is_dir() else [source]
    if not files:
        raise CommandError(f"WAV ファイルがありません: {source}")
    if args.text and len(files) != 1:
        raise CommandError("--text は WAV を1つだけ取り込むときに使えます。")
    grant_id = workspace.grant_id()
    known = {asset.asset_id: asset for asset in workspace.registry.list_assets()}
    imported = 0
    for path in files:
        asset_id = path.stem
        if asset_id in known:
            # Recordings of a revoked consent stay unusable; under a new consent the same
            # file is registered again as a separate recording.
            asset_id = f"{path.stem}-{grant_id[:8]}"
            if known[path.stem].consent_grant_id == grant_id or asset_id in known:
                print(f"{path.stem}: 登録済みのため飛ばしました。")
                continue
        sidecar = path.with_suffix(".txt")
        text = args.text or (sidecar.read_text(encoding="utf-8-sig") if sidecar.exists() else None)
        try:
            _register(workspace, path, asset_id, text)
        except (ValueError, OSError) as exc:
            print(f"{path.stem}: 取り込めませんでした: {exc}")
            continue
        imported += 1
        print(f"{path.stem}: 取り込みました。{'' if text else '（台詞が未設定です）'}")
    print(f"{imported} 件を取り込みました。学習に使うには myvoice review で確認してください。")


def list_recordings(workspace: Workspace, args: argparse.Namespace) -> None:
    assets = workspace.registry.list_assets()
    for asset in assets:
        print(f"{asset.asset_id}\t{asset.review_status.value}\t{asset.duration_seconds:.1f}s\t"
              f"{asset.transcript or '（台詞なし）'}")
    approved = [a for a in assets if a.review_status is ReviewStatus.APPROVED]
    print(f"合計 {len(assets)} 件、承認済み {len(approved)} 件 "
          f"{sum(a.duration_seconds for a in approved):.0f} 秒")


def set_text(workspace: Workspace, args: argparse.Namespace) -> None:
    workspace.registry.set_transcript(args.asset_id, args.text)
    print("台詞を保存しました。未確認の状態なので、myvoice review で確認してください。")


def review(workspace: Workspace, args: argparse.Namespace) -> None:
    registry = workspace.registry
    for asset in registry.list_assets(ReviewStatus.PENDING):
        while True:
            asset = registry.get(asset.asset_id)
            print(f"\n{asset.asset_id}\n  音声: {asset.local_path}\n  台詞: {asset.transcript or '（未設定）'}")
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
        if action in "ar":
            registry.review(asset.asset_id, approve=action == "a", reviewer=REVIEWER)
    print("確認待ちの録音はありません。" if not registry.list_assets(ReviewStatus.PENDING) else "終了しました。")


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
    problems = workspace.engine().problems()
    print("学習エンジンは使用できます。" if not problems else "未完了の項目:\n- " + "\n- ".join(problems))


def train(workspace: Workspace, args: argparse.Namespace) -> None:
    if args.resume:
        config = TrainingConfig(**workspace.store.run(args.resume).config)
        print("開始時と同じ録音と設定で続けます。--steps などの指定は使いません。")
    else:
        config = TrainingConfig(max_steps=args.steps or PRESETS[args.preset],
                                batch_size=args.batch_size, seed=args.seed, device=args.device)

    def on_snapshot(snapshot: DatasetSnapshot) -> None:
        print(f"学習: {len(snapshot.training)} 件 {snapshot.training_seconds:.0f} 秒 / "
              f"評価用に除外: {len(snapshot.held_out)} 件 / 対象外: {len(snapshot.excluded)} 件")
        for asset_id, reason in snapshot.excluded.items():
            print(f"  対象外 {asset_id}: {reason}")
        if snapshot.training_seconds < RECOMMENDED_TRAINING_SECONDS:
            print(f"  注意: {RECOMMENDED_TRAINING_SECONDS:.0f} 秒以上の録音を推奨します。")

    def on_progress(progress: Progress) -> None:
        label = "検証" if progress.validation else "学習"
        print(f"[{progress.step}/{config.max_steps}] {label} loss={progress.loss:.4f}", flush=True)

    if args.resume:
        model = workspace.service().resume(args.resume, on_progress=on_progress)
    else:
        model = workspace.service().train(subject_id=SUBJECT_ID, config=config,
                                          on_progress=on_progress, on_snapshot=on_snapshot)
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
    workspace.service().compare(args.model_id, device=args.device,
                                on_pair=lambda done, total: print(f"{done}/{total} 組を生成しました。"))
    try:
        print("声の類似度と読み誤りを測定しています。")
        workspace.service().measure(args.model_id)
    except EngineError as exc:
        print(f"測定できませんでした。聞き比べはそのまま行えます。\n{exc}")
    print(f"次は myvoice judge {args.model_id} で聞き比べてください。")


def judge(workspace: Workspace, args: argparse.Namespace) -> None:
    pairs = workspace.store.pairs(args.model_id)
    if not pairs:
        raise CommandError(f"先に myvoice compare {args.model_id} を実行してください。")
    print("どちらが学習後の声かは伏せています。自分の声らしく自然な方を選んでください。")
    for pair in pairs:
        a, b = (pair.trained_path, pair.baseline_path) if pair.trained_is_a else \
            (pair.baseline_path, pair.trained_path)
        print(f"\n{pair.text}\n  A: {a}\n  B: {b}")
        answer = _ask("a / b / s=同じ: ", "abs")
        if answer == "s":
            vote = Vote.SAME
        else:
            vote = Vote.TRAINED if (answer == "a") == pair.trained_is_a else Vote.BASELINE
        workspace.store.vote(pair.pair_id, vote)
    votes = [pair.vote for pair in workspace.store.pairs(args.model_id)]
    print(f"\n学習後 {votes.count(Vote.TRAINED)} / 比較元 {votes.count(Vote.BASELINE)} / "
          f"同じ {votes.count(Vote.SAME)}")
    # Shown only after voting so that the numbers cannot sway the listener.
    if measured := workspace.store.measurements(args.model_id):
        print("\n参考の測定値（類似度は高いほど本人に近い、読み誤り率は低いほど明瞭）")
        for source, label in (("real", "本人の録音"), ("baseline", "比較元"), ("trained", "学習後")):
            print(f"  {label}: 類似度 {measured[source].similarity:.3f} / 読み誤り率 {measured[source].cer:.1%}")


def promote(workspace: Workspace, args: argparse.Namespace) -> None:
    model = workspace.service().promote(args.model_id)
    print(f"使用するモデルを切り替えました: {model.model_id}")


def speak(workspace: Workspace, args: argparse.Namespace) -> None:
    model = workspace.store.model(args.model) if args.model else workspace.store.promoted(SUBJECT_ID)
    if model is None:
        raise CommandError("使用中のモデルがありません。myvoice promote で選んでください。")
    output = Path(args.output).expanduser().resolve()
    workspace.service().speak(model, args.text, output, seed=args.seed, device=args.device)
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

    consent = commands.add_parser("consent", help="学習への同意と撤回").add_subparsers(required=True)
    add(consent, "grant", consent_grant, "学習に同意する")
    add(consent, "revoke", consent_revoke, "同意を撤回する")

    add(commands, "delete-data", delete_data, "撤回済みの録音とモデルを削除する")
    add(commands, "devices", devices, "マイクの一覧を表示する")
    command = add(commands, "record", record, "文章を見ながら録音する")
    command.add_argument("--device", type=int, help="マイクの番号（myvoice devices で確認）")
    command.add_argument("--sample-rate", type=int, default=48000)
    command = add(commands, "import", import_audio, "録音済みの WAV を取り込む")
    command.add_argument("path", help="WAV ファイル、または WAV と同名の .txt が入ったフォルダー")
    command.add_argument("--text", help="話している内容")
    add(commands, "recordings", list_recordings, "録音の一覧を表示する")
    command = add(commands, "set-text", set_text, "録音の台詞を設定・訂正する")
    command.add_argument("asset_id")
    command.add_argument("text")
    add(commands, "review", review, "取り込んだ録音を確認して承認する")

    engine = commands.add_parser("engine", help="学習エンジンの設定").add_subparsers(required=True)
    command = add(engine, "setup", engine_setup, "Irodori-TTS のフォルダーを登録する")
    command.add_argument("directory")
    add(engine, "fetch", engine_fetch, "公開モデルをダウンロードする")
    add(engine, "check", engine_check, "使用できる状態か確認する")

    device_help = "計算に使う装置（例: cuda, cpu）。省略時は自動"
    command = add(commands, "train", train, "承認済みの録音で学習する")
    command.add_argument("--resume", metavar="実行名", help="止まった学習を続きから行う（myvoice models で確認）")
    command.add_argument("--preset", choices=PRESETS, default="standard")
    command.add_argument("--steps", type=int, help="学習の回数。指定すると preset より優先")
    command.add_argument("--batch-size", type=int, default=TrainingConfig().batch_size)
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--device", help=device_help)
    add(commands, "models", list_models, "学習の履歴とモデルの一覧を表示する")
    for name, handler, text in (("compare", compare, "聞き比べ用の音声を作る"),
                                ("judge", judge, "聞き比べて結果を記録する"),
                                ("promote", promote, "使用するモデルにする（以前のモデルに戻すときも同じ）")):
        command = add(commands, name, handler, text)
        command.add_argument("model_id")
        if name == "compare":
            command.add_argument("--device", help=device_help)
    command = add(commands, "speak", speak, "学習した声で WAV を作る")
    command.add_argument("text")
    command.add_argument("--output", required=True, help="保存先の WAV（上書きはしない）")
    command.add_argument("--model", help="省略時は使用中のモデル")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--device", help=device_help)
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
    except (CommandError, EngineError, RecordingError, TrainingInProgress, ValueError, OSError,
            sqlite3.Error) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
