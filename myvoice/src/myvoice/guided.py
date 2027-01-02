"""The two guided flows: the first session that creates consent and the base voice, and the
rounds that add recordings and train again."""
from __future__ import annotations

import argparse
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .capture import RecordingController, create_windows_recorder
from .consent import ConsentScope, issue_grant
from .steps import (not_ready_message, record_session, recording_lock, recordings_missing, require_engine,
                    run_compare, run_judge, run_training, sentences_left, take, training_busy)
from .training.config import PRESETS, TrainingConfig
from .training.engine import EngineError
from .training.lock import TrainingInProgress
from .training.service import RecordingsMissing
from .training.snapshot import MIN_TRAINING_CLIPS, MIN_TRAINING_SECONDS, RECOMMENDED_TRAINING_SECONDS
from .training.store import VoiceModel, Vote
from .workspace import (REVIEWER, SPOKEN_POLICY_VERSION, SUBJECT_ID, CommandError, Workspace, ask,
                        register_recording)

BASE_TARGET_SECONDS = RECOMMENDED_TRAINING_SECONDS
ROUND_TARGET_SECONDS = 120.0  # Added per round by default; a starting point, not a measured optimum.
CONSENT_STATEMENT = "私は、自分の声をこのパソコンの中で音声モデルの学習に使うことに同意します。"
JST = timezone(timedelta(hours=9))


def training_config(args: argparse.Namespace, stopped: TrainingConfig | None = None) -> TrainingConfig:
    """What was asked for; the rest comes from the ``stopped`` training, or from the defaults."""
    asked = {"max_steps": args.steps or (PRESETS[args.preset] if args.preset else None),
             "batch_size": args.batch_size, "seed": args.seed, "device": args.device}
    return replace(stopped or TrainingConfig(),
                   **{name: value for name, value in asked.items() if value is not None})


def _consent_by_voice(workspace: Workspace, recorder: RecordingController,
                      args: argparse.Namespace) -> None:
    """Issue the consent only once its statement has been read aloud and confirmed.

    The caller holds the recording lock, so no second consent can be given meanwhile.
    """
    print("自分の声を、この PC の中で音声モデルの学習に使うことへの同意です。\n"
          "録音とモデルは外部へ送信しません。同意は myvoice consent revoke でいつでも撤回できます。\n"
          "本人確認の機能は未実装のため、以下は自己申告として記録します。")
    if ask("収録するのは自分自身の声ですか？ [y/n]: ", "yn") != "y":
        raise CommandError("本人以外の声は学習できません。")
    print(f"\n同意する場合は、次の文を読み上げて録音してください。最初の録音として保存します。\n  {CONSENT_STATEMENT}")
    asset_id = f"consent-{datetime.now():%Y%m%d%H%M%S%f}"
    path = workspace.home / "recordings" / f"{asset_id}.wav"
    while True:
        if ask("r=録音して同意する q=やめる: ", "rq") == "q":
            raise CommandError("同意が無いため、中止しました。")
        if take(recorder, path, sample_rate=args.sample_rate, device=args.mic) is not None:
            break
    grant = None
    try:
        if workspace.active_grant_id():
            raise CommandError("同意は既に記録されています。myvoice start をもう一度実行してください。")
        grant = workspace.ledger.issue(issue_grant(
            subject_id=SUBJECT_ID, scopes={ConsentScope.BASE_VOICE_TRAINING}, identity_verified=True,
            explicitly_approved=True, policy_version=SPOKEN_POLICY_VERSION))
        register_recording(workspace, path, asset_id, CONSENT_STATEMENT)
        workspace.registry.review(asset_id, approve=True, reviewer=REVIEWER, note="consent statement")
    except BaseException:
        # Without its spoken statement the consent must not stand, and without a consent
        # the recording must not stay.
        with suppress(OSError):
            path.unlink(missing_ok=True)
        if grant is not None:
            try:
                workspace.registry.forget(asset_id)
            finally:
                workspace.ledger.revoke(grant.grant_id)
        raise
    print("同意を記録しました。")


def _train(workspace: Workspace, args: argparse.Namespace) -> VoiceModel:
    service = workspace.service()
    stopped = service.stopped_run(SUBJECT_ID)
    before = TrainingConfig(**stopped.config) if stopped else None
    saved = stopped is not None and service.has_checkpoint(stopped.run_id)
    if before and before.device and not saved:
        # Nothing shows that training works there, and a mistyped device would make every
        # further attempt fail the same way.
        if args.device is None:
            print(f"前回の --device {before.device} は引き継ぎません（途中保存まで進まなかったため）。"
                  "同じ装置を使うときは、もう一度付けて実行します。")
        before = replace(before, device=None)
    config = training_config(args, before)
    run_id = service.resumable_run(SUBJECT_ID, config)
    if run_id:
        print("前回止まった学習の続きから進めます。" if saved else
              "前回の学習は途中保存まで進んでいないため、最初から学習します。")
    elif stopped:
        print("前回止まった学習とは録音・設定・エンジンの版のどれかが違うため、最初から学習します。")
    # A setting that was not asked for this time must not take effect unseen.
    default, plain = TrainingConfig(), training_config(args)
    taken_over = [f"{option} {getattr(config, name)}" for option, name in (
        ("--steps", "max_steps"), ("--batch-size", "batch_size"), ("--seed", "seed"), ("--device", "device"))
        if getattr(config, name) != getattr(plain, name) == getattr(default, name)]
    if taken_over:
        print(f"前回の設定を引き継ぎます: {' '.join(taken_over)}（変えるときは、その指定を付けて実行します）")
    try:
        return run_training(workspace, config, resume=run_id)
    except EngineError as exc:
        raise CommandError(
            f"学習が完了しませんでした。録音は保存済みです。\n{exc}\n"
            "同じコマンドをもう一度実行すると、続きから、または最初からやり直します。"
            "GPU のメモリ不足のときは --batch-size 1 を付けてください。"
            "特定の録音が原因のときは、myvoice review <録音の名前> でその録音を却下すると、除いて学習できます。") from exc


def _base_progress(workspace: Workspace) -> str | None:
    """The line shown before each sentence of the first session; None once the base can be made."""
    selection = workspace.selection()
    if selection.sufficient and selection.usable_seconds >= BASE_TARGET_SECONDS:
        return None
    line = f"ベース用の録音: {selection.usable_seconds:.0f} / {BASE_TARGET_SECONDS:.0f} 秒"
    if selection.usable_seconds >= BASE_TARGET_SECONDS:
        # Long enough, but in too few pieces once the evaluation sentences are set aside.
        line += (f"（学習には評価用を除いて {MIN_TRAINING_CLIPS} 件・{MIN_TRAINING_SECONDS:.0f} 秒以上が必要です。"
                 f"いま {len(selection.training)} 件 {selection.training_seconds:.0f} 秒）")
    return line


def start(workspace: Workspace, args: argparse.Namespace,
          recorder: RecordingController | None = None) -> None:
    """First session: consent, the recordings for the base, and the base voice itself."""
    service = workspace.service()
    if workspace.active_grant_id() and service.voice_in_use(SUBJECT_ID):
        print("ベースの声は作成済みです。録音を足して精度を上げるには myvoice improve を実行してください。")
        return
    if training_busy(workspace):
        raise TrainingInProgress("training, a comparison or a deletion is running in another window")
    lost = service.current_model(SUBJECT_ID) if workspace.active_grant_id() else None
    if lost and not service.unfinished_run(SUBJECT_ID):  # That training was already decided on.
        print(recordings_missing(lost.model_id))
        if ask("新しいベースの声を作りますか？ y=作る n=やめる: ", "yn") == "n":
            return
    if service.engine.problems():
        print("学習エンジンの準備がまだです。収録は先に進められます。"
              "準備の手順は docs/TRAINING.md の「セットアップ」を参照してください。\n")
    with recording_lock(workspace):
        if workspace.active_grant_id() is None:
            recorder = recorder or create_windows_recorder()
            _consent_by_voice(workspace, recorder, args)
        # Recording more now would make a training that stopped early start over.
        unfinished = service.unfinished_run(SUBJECT_ID) is not None
        if unfinished:
            print("前回の学習が完了していません。収録は飛ばして、その学習から進めます。")
        elif _base_progress(workspace) is not None:
            print(f"\nベースの声に使う録音を集めます。目安は {BASE_TARGET_SECONDS:.0f} 秒です。"
                  "途中でやめても、myvoice start で続きから再開できます。")
            record_session(workspace, recorder or create_windows_recorder(),
                           sample_rate=args.sample_rate, device=args.mic,
                           progress=lambda recorded: _base_progress(workspace))
    selection = workspace.selection()
    if not selection.sufficient:
        print(f"{not_ready_message(selection)}\n"
              "myvoice start をもう一度実行すると、続きから収録できます。"
              "録音済みの WAV は myvoice import と myvoice review で足せます。")
        return
    if not unfinished and selection.usable_seconds < BASE_TARGET_SECONDS and ask(
            f"目安の {BASE_TARGET_SECONDS:.0f} 秒に届いていません（いま {selection.usable_seconds:.0f} 秒）。"
            "この録音でベースを作りますか？ y=作る n=後で続きを録る: ", "yn") == "n":
        print("myvoice start をもう一度実行すると、続きから収録できます。")
        return
    model = None if unfinished else service.base_candidate(SUBJECT_ID)
    if model is None:
        require_engine(service)
        print("\nベースの声を学習します。")
        model = _train(workspace, args)
    service.adopt_base(model.model_id)
    print(f"\nベースの声ができました: {model.model_id}\n"
          "  声を出す: myvoice speak \"こんにちは。\" --output hello.wav\n"
          "  精度を上げる: myvoice improve（録音を足して学習し直し、聞き比べて良ければ切り替えます）")


def _verdict(workspace: Workspace, model_id: str, baseline: str) -> bool | None:
    """Result of the stored comparison with ``baseline``; None while it is missing or unfinished."""
    pairs = workspace.store.pairs(model_id)
    votes = [pair.vote for pair in pairs]
    if not pairs or None in votes or {pair.baseline for pair in pairs} != {baseline}:
        return None
    return votes.count(Vote.TRAINED) > votes.count(Vote.BASELINE)


def _comparison_ready(workspace: Workspace, model_id: str, baseline: str) -> bool:
    """Whether the audio of a comparison with ``baseline`` is still there to be judged."""
    pairs = workspace.store.pairs(model_id)
    return bool(pairs) and {pair.baseline for pair in pairs} == {baseline} and all(
        Path(path).is_file() for pair in pairs for path in (pair.trained_path, pair.baseline_path))


def improve(workspace: Workspace, args: argparse.Namespace,
            recorder: RecordingController | None = None) -> None:
    """One round: add recordings, train on everything, and switch only if the result sounds better.

    A round that was interrupted continues where it stopped: training from its last
    checkpoint, listening from the first pair without an answer.
    """
    workspace.grant_id()
    service = workspace.service()
    current = service.voice_in_use(SUBJECT_ID)
    if current is None:
        if lost := service.current_model(SUBJECT_ID):
            raise RecordingsMissing(lost.model_id)
        raise CommandError("ベースの声がまだありません。先に myvoice start を実行してください。")
    if training_busy(workspace):
        raise TrainingInProgress("training, a comparison or a deletion is running in another window")
    model = service.latest_candidate(SUBJECT_ID)
    won = _verdict(workspace, model.model_id, current.model_id) if model else None
    if won is False:
        model = None  # Judged and not preferred: a new round begins.
    elif model is not None and won is None and (
            # A training that stopped later means that this comparison was already given up.
            service.unfinished_run(SUBJECT_ID) or ask(
                f"前回学習した声（{model.model_id}）の聞き比べが済んでいません。"
                "続けますか？ y=聞き比べる n=録音を足して学習し直す: ", "yn") == "n"):
        model = None
    if model is None:
        won = None
        if service.unfinished_run(SUBJECT_ID):
            # Recording more now would make that training start over.
            print("前回の学習が完了していません。録音は足さずに、その学習から進めます。")
        else:
            def progress(recorded: float) -> str | None:
                # Counted from the last training, so that a round which was interrupted
                # after recording does not ask for the same amount again.
                added = service.untrained_seconds(SUBJECT_ID)
                return None if added >= args.seconds else f"今回の追加録音: {added:.0f} / {args.seconds:.0f} 秒"

            if not args.no_record and progress(0.0) is None:
                print("前回の学習の後に足した録音が、今回の目安に届いています。収録は飛ばして学習に進みます。")
            elif not args.no_record:
                if service.engine.problems():
                    print("学習エンジンの準備がまだです。収録は先に進められます。"
                          "準備の手順は docs/TRAINING.md の「セットアップ」を参照してください。\n")
                print(f"精度を上げるための録音を足します。今回の目安は {args.seconds:.0f} 秒です。")
                with recording_lock(workspace):
                    record_session(workspace, recorder or create_windows_recorder(),
                                   sample_rate=args.sample_rate, device=args.mic, progress=progress)
            more = sentences_left(workspace)
            if not service.data_changed(SUBJECT_ID):
                print("前回の学習から、使える録音が変わっていません。"
                      f"{'myvoice improve で録音するか、' if more else ''}"
                      "myvoice import と myvoice review で取り込んでから、もう一度実行してください。\n"
                      "設定だけを変えて学習し直すときは myvoice train を使います。"
                      "その後の聞き比べは myvoice improve で続けられます。")
                return
            added = service.untrained_seconds(SUBJECT_ID)
            if more and not args.no_record and added < args.seconds and ask(
                    f"今回の目安の {args.seconds:.0f} 秒に届いていません（いま {added:.0f} 秒）。"
                    "ここまでの録音で学習しますか？ y=学習する n=後で続きを録る: ", "yn") == "n":
                print("myvoice improve をもう一度実行すると、続きから収録できます。")
                return
        require_engine(service)
        print("\nこれまでの録音すべてで学習します。")
        model = _train(workspace, args)
    if won is None:
        if _comparison_ready(workspace, model.model_id, current.model_id):
            print("\n前回の聞き比べの続きです。")
        else:
            require_engine(service)
            print("\n使用中の声と聞き比べるための音声を作ります。")
            # A training that was continued may have run on a device that was not named again.
            trained_on = workspace.store.run(model.run_id).config.get("device")
            run_compare(workspace, model.model_id, device=args.device or trained_on)
        print("途中でやめても、myvoice improve で続きから再開できます。")
        won = run_judge(workspace, model.model_id)
    if won:
        service.promote(model.model_id)
        print(f"\n使用する声を切り替えました: {model.model_id}\n"
              f"元に戻すときは myvoice promote {current.model_id} を実行してください。")
    else:
        print("\n今回は切り替えませんでした。使用中の声はそのままです。"
              "録音を足して、もう一度 myvoice improve を試せます。")


def status(workspace: Workspace, args: argparse.Namespace) -> None:
    """Where the owner stands, and the one command to run next."""
    granted = workspace.active_grant_id() is not None
    print(f"同意: {'有効' if granted else '撤回済み' if workspace.consents() else 'まだありません'}")
    pending = len(workspace.pending_review())
    print(f"使える録音: {workspace.selection().usable_seconds:.0f} 秒（ベースの目安 {BASE_TARGET_SECONDS:.0f} 秒）"
          + (f"、確認待ち {pending} 件" if pending else ""))
    service = workspace.service()
    problems = service.engine.problems()
    print("学習エンジン: " + ("使用できます" if not problems else "準備がまだです（myvoice engine check で確認）"))
    busy = training_busy(workspace)
    unfinished = not busy and service.unfinished_run(SUBJECT_ID) is not None
    if busy:
        print("実行中の処理: 別の窓で、学習・聞き比べ・削除のどれかが動いています")
    elif unfinished:
        print("前回の学習: 完了していません")
    current = service.voice_in_use(SUBJECT_ID) if granted else None
    won = None
    if current is None and granted and (lost := service.current_model(SUBJECT_ID)):
        print(f"使用中の声: {recordings_missing(lost.model_id)}")
        step = ("myvoice import <移動先のフォルダー>（録音が残っていないときは、"
                "myvoice start で新しいベースの声を作ります）")
    elif current is None:
        print("使用中の声: まだありません")
        step = "myvoice start（同意と最初の収録をして、ベースの声を作ります）"
    else:
        snapshot = service.snapshot_of(current)
        created = datetime.fromisoformat(current.created_at).astimezone(JST)
        print(f"使用中の声: {current.model_id}（録音 {snapshot.usable_seconds:.0f} 秒で学習、"
              f"{created:%Y-%m-%d %H:%M} JST 作成）")
        step = "myvoice improve（録音を足して学習し直し、聞き比べて良ければ切り替えます）"
        candidate = service.latest_candidate(SUBJECT_ID)
        won = _verdict(workspace, candidate.model_id, current.model_id) if candidate else False
        if won:
            print(f"切り替え待ちの声: {candidate.model_id}（聞き比べで選ばれています）")
            step = "myvoice improve（前回選んだ声への切り替えから続けます）"
        elif won is None:
            print(f"聞き比べ待ちの声: {candidate.model_id}")
            step = "myvoice improve（前回学習した声の聞き比べから続けます）"
    if busy:
        step = "実行中の処理が終わるのを待ちます（終わった後に myvoice status で確認できます）"
    elif unfinished and not won:
        # Reviewing first would change the recordings, and the training would start over.
        step = ("myvoice start" if current is None else "myvoice improve") + "（止まった学習から進めます" + (
            "。確認待ちの録音は、その後で myvoice review で確認します）" if pending else "）")
    elif pending and not unfinished:
        step = "myvoice review（取り込んだ録音を確認します）"
    print(f"次にやること: {step}")
