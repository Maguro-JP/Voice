"""Interactive steps that the single commands and the guided flows share."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager, suppress
from datetime import datetime
from pathlib import Path

from .audio_quality import inspect_wav
from .capture import RecordingController, RecordingError
from .consent import ConsentError
from .dataset import ReviewStatus
from .prompts import PROMPT_BANK, select_next_prompt
from .training.config import TrainingConfig
from .training.engine import EngineError, Progress
from .training.lock import TrainingInProgress, exclusive_lock
from .training.service import TrainingService
from .training.snapshot import (MAX_CLIP_SECONDS, MIN_CLIP_SECONDS, MIN_TRAINING_CLIPS, MIN_TRAINING_SECONDS,
                                RECOMMENDED_TRAINING_SECONDS, DatasetNotReady, DatasetSnapshot)
from .training.store import VoiceModel, Vote
from .workspace import REVIEWER, SUBJECT_ID, CommandError, Workspace, ask, print_warnings

# Why a recording is left out of training, in the order shown.
_EXCLUSION_LABELS = {
    "review_pending": "確認待ち（myvoice review で確認できます）",
    "transcript_missing": "台詞が未設定",
    "longer_than_60_seconds": "60 秒を超える",
    "shorter_than_1_second": "1 秒未満",
    "audio_missing": "ファイルが見つからない",
    "audio_changed_after_registration": "登録後に音声が変わった",
    "duplicate_audio": "同じ音声の重複",
    "review_rejected": "却下済み",
    "consent_not_active": "同意を撤回済み",
    "consent_subject_mismatch": "同意した本人と一致しない",
}
_WHICH_RECORDINGS = "（どの録音かは myvoice recordings で確認できます）"


def recording_lock(workspace: Workspace) -> AbstractContextManager[None]:
    """Held while takes are made and consent is given, so that neither a deletion nor a
    second consent dialogue can run in between."""
    return exclusive_lock(workspace.home / "recording.lock")


def training_busy(workspace: Workspace) -> bool:
    """Whether another window is training, comparing or deleting right now."""
    try:
        with exclusive_lock(workspace.home / "runs" / "training.lock"):
            return False
    except TrainingInProgress:
        return True


def require_engine(service: TrainingService) -> None:
    """Stop with the next step to take while the engine cannot be used."""
    if problems := service.engine.problems():
        raise CommandError(
            "学習エンジンの準備ができていません。録音などのデータは、そのまま残っています。\n"
            "docs/TRAINING.md の「セットアップ」を済ませて myvoice engine check で確認し、"
            "同じコマンドをもう一度実行してください。\n- " + "\n- ".join(problems))


def recordings_missing(model_id: str) -> str:
    """What to do about a voice that lost every recording it was trained on."""
    return (f"{model_id} の学習に使った録音のファイルが見つからないか、内容が変わっているため、いまはこの声を使えません。\n"
            "録音を移動した場合は、移動先を myvoice import すると、そのまま使えるようになります。")


def microphone_unavailable(error: RecordingError, advice: str = "") -> CommandError:
    """What to tell the owner when the microphone cannot be used at all."""
    if isinstance(error.__cause__, ImportError):
        return CommandError("マイクで録音する機能が入っていません。myvoice フォルダーで "
                            "python -m pip install -e \".[audio]\" を実行してください。")
    return CommandError(f"マイクを使えませんでした（{error}）。マイクの接続を確かめてください。{advice}")


def take(recorder: RecordingController, path: Path, *, sample_rate: int, device: int | None) -> float | None:
    """Record one take and ask whether to keep it. Returns its length; None if it was discarded.

    The file exists afterwards only if the take was confirmed.
    """
    try:
        recorder.start(path, sample_rate_hz=sample_rate, device=device)
    except RecordingError as exc:
        # Unlike a glitch during a take, this rarely goes away by trying again.
        raise microphone_unavailable(
            exc, "マイクが複数あるときは、myvoice devices で番号を調べて --mic で指定します。"
                 "これまでに採用した録音は保存されています。") from exc
    try:
        input("録音中です。読み終えたら Enter を押してください。")
    except BaseException:
        recorder.cancel()
        raise
    try:
        try:
            result = recorder.stop()
        except RecordingError as exc:
            # A glitch of the audio device spoils one take, not the session.
            print(f"  録音に失敗しました（{exc}）。もう一度録音してください。")
            accepted = False
        else:
            print_warnings(inspect_wav(path))
            print(f"  {result.duration_seconds:.1f} 秒")
            if MIN_CLIP_SECONDS <= result.duration_seconds <= MAX_CLIP_SECONDS:
                accepted = ask("文章どおりに読めましたか？ y=採用 n=録り直し: ", "yn") == "y"
            else:  # For instance, Enter was not pressed after reading.
                print(f"  学習に使えるのは {MIN_CLIP_SECONDS:.0f}〜{MAX_CLIP_SECONDS:.0f} 秒の録音です。"
                      "もう一度録音してください。")
                accepted = False
    except BaseException:
        with suppress(OSError):
            path.unlink(missing_ok=True)
        raise
    if not accepted:
        with suppress(OSError):
            path.unlink(missing_ok=True)
        return None
    return result.duration_seconds


def _recorded_sentences(workspace: Workspace) -> set[str]:
    """The prompts that need no reading any more.

    Sentences read under an earlier, revoked consent are offered again: those recordings
    can no longer be used. So are the rejected ones.
    """
    active = {grant.grant_id for grant in workspace.consents() if grant.active}
    prompt_ids = {p.text: p.prompt_id for p in PROMPT_BANK}
    return {prompt_ids[a.transcript] for a in workspace.registry.list_assets()
            if a.consent_grant_id in active and a.review_status is not ReviewStatus.REJECTED
            and a.transcript in prompt_ids}


def sentences_left(workspace: Workspace) -> bool:
    """Whether a recording session still has something to offer."""
    return not _recorded_sentences(workspace).issuperset(p.prompt_id for p in PROMPT_BANK)


def record_session(workspace: Workspace, recorder: RecordingController, *, sample_rate: int,
                   device: int | None,
                   progress: Callable[[float], str | None] = lambda recorded: "") -> float:
    """Offer sentences to read until enough is recorded, the user stops, or none are left.

    ``progress`` receives the length recorded in this session and returns the line to show
    before the next sentence, or None once enough has been recorded. Returns that length.
    """
    grant_id = workspace.grant_id()
    categories = {p.prompt_id: p.category for p in PROMPT_BANK}
    completed = _recorded_sentences(workspace)
    counts: dict[str, int] = {}
    for prompt_id in completed:
        counts[categories[prompt_id]] = counts.get(categories[prompt_id], 0) + 1
    saved, seconds = 0, 0.0
    while prompt := select_next_prompt(completed, counts):
        line = progress(seconds)
        if line is None:
            break
        if line:
            print(f"\n{line}")
        print(f"\n[{len(completed) + 1}/{len(PROMPT_BANK)}] {prompt.text}")
        action = ask("r=録音 s=飛ばす q=終了: ", "rsq")
        if action == "q":
            break
        if action == "r":
            asset_id = f"{prompt.prompt_id}-{datetime.now():%Y%m%d%H%M%S%f}"
            path = workspace.home / "recordings" / f"{asset_id}.wav"
            duration = take(recorder, path, sample_rate=sample_rate, device=device)
            if duration is None:
                continue
            try:
                workspace.registry.register(
                    path, asset_id=asset_id, subject_id=SUBJECT_ID, duration_seconds=duration,
                    sample_rate_hz=sample_rate, consent_grant_id=grant_id, transcript=prompt.text)
            except BaseException:
                with suppress(OSError):  # Consent may have been withdrawn meanwhile: keep nothing.
                    path.unlink(missing_ok=True)
                raise
            workspace.registry.review(asset_id, approve=True, reviewer=REVIEWER,
                                      note="confirmed right after recording")
            saved += 1
            seconds += duration
        completed.add(prompt.prompt_id)
        counts[prompt.category] = counts.get(prompt.category, 0) + 1
    else:
        print("\n残りは飛ばした文章だけです。次回また表示されます。" if sentences_left(workspace) else
              "\n用意された文章はすべて収録済みです。さらに足すには、録音済みの WAV を "
              "myvoice import と myvoice review で取り込んでください。")
    print(f"\n{saved} 件を保存しました。")
    return seconds


def not_ready_message(snapshot: DatasetSnapshot) -> str:
    """Why training cannot start on this selection, and which recordings could still count."""
    message = (f"学習に使える録音が足りません。評価用に取り分ける分を除いて {MIN_TRAINING_CLIPS} 件・"
               f"{MIN_TRAINING_SECONDS:.0f} 秒以上が必要です"
               f"（いま {len(snapshot.training)} 件 {snapshot.training_seconds:.0f} 秒）。")
    if excluded := excluded_summary(snapshot):
        message += f"\n学習の対象外になっている録音: {excluded}{_WHICH_RECORDINGS}"
    return message


def exclusion_label(reason: str) -> str:
    """Why a recording is left out of training, in words."""
    return _EXCLUSION_LABELS.get(reason, reason)


def excluded_summary(snapshot: DatasetSnapshot) -> str:
    """How many recordings are left out of training, by reason."""
    reasons = Counter(snapshot.excluded.values())
    known = [f"{label} {reasons.pop(reason)} 件" for reason, label in _EXCLUSION_LABELS.items()
             if reason in reasons]
    return "、".join(known + [f"{reason} {count} 件" for reason, count in reasons.items()])


def run_training(workspace: Workspace, config: TrainingConfig, *, resume: str | None = None) -> VoiceModel:
    """Train on every approved recording, or continue the stopped run ``resume``."""
    service = workspace.service()
    require_engine(service)
    if resume:
        config = TrainingConfig(**workspace.store.run(resume).config)

    def on_snapshot(snapshot: DatasetSnapshot) -> None:
        print(f"学習: {len(snapshot.training)} 件 {snapshot.training_seconds:.0f} 秒 / "
              f"評価用に除外: {len(snapshot.held_out)} 件")
        if excluded := excluded_summary(snapshot):
            print(f"  対象外: {excluded}{_WHICH_RECORDINGS}")
        # Counted like the target of the first session: everything usable, evaluation included.
        if snapshot.usable_seconds < RECOMMENDED_TRAINING_SECONDS:
            print(f"  注意: 録音は合計 {RECOMMENDED_TRAINING_SECONDS:.0f} 秒以上を推奨します"
                  f"（いま {snapshot.usable_seconds:.0f} 秒）。")

    def on_progress(progress: Progress) -> None:
        label = "検証" if progress.validation else "学習"
        print(f"[{progress.step}/{config.max_steps}] {label} loss={progress.loss:.4f}", flush=True)

    try:
        if resume:
            return service.resume(resume, on_progress=on_progress)
        return service.train(subject_id=SUBJECT_ID, config=config, on_progress=on_progress,
                             on_snapshot=on_snapshot)
    except DatasetNotReady as exc:
        raise CommandError(not_ready_message(exc.snapshot)) from None


def run_compare(workspace: Workspace, model_id: str, *, device: str | None) -> None:
    service = workspace.service()
    require_engine(service)
    service.compare(model_id, device=device,
                    on_pair=lambda done, total: print(f"{done}/{total} 組を生成しました。"))
    try:
        print("声の類似度と読み誤りを測定しています。")
        service.measure(model_id)
    except ConsentError:
        raise
    except (EngineError, ValueError, OSError, KeyError) as exc:
        print(f"測定できませんでした。聞き比べはそのまま行えます。\n{exc}")


def run_judge(workspace: Workspace, model_id: str) -> bool:
    """Ask for a blind vote on every pair. Returns whether the trained voice was preferred.

    An interrupted session continues with the pairs that have no vote yet. Once every
    pair has one, judging again asks for all of them anew.
    """
    # A voice whose consent was withdrawn is not judged any more.
    workspace.service().require_consent(workspace.store.model(model_id))
    pairs = workspace.store.pairs(model_id)
    if not pairs:
        raise CommandError(f"先に myvoice compare {model_id} を実行してください。")
    unanswered = [pair for pair in pairs if pair.vote is None]
    if unanswered and len(unanswered) < len(pairs):
        print(f"{len(pairs) - len(unanswered)} 組は回答済みです。残りの {len(unanswered)} 組から続けます。")
    pairs = unanswered or pairs
    print("どちらが学習後の声かは伏せています。音声ファイルを再生して聞き比べ、"
          "自分の声らしく自然な方を選んでください。")
    for pair in pairs:
        a, b = (pair.trained_path, pair.baseline_path) if pair.trained_is_a else \
            (pair.baseline_path, pair.trained_path)
        print(f"\n{pair.text}\n  A: {a}\n  B: {b}")
        answer = ask("a / b / s=同じ: ", "abs")
        if answer == "s":
            vote = Vote.SAME
        else:
            vote = Vote.TRAINED if (answer == "a") == pair.trained_is_a else Vote.BASELINE
        workspace.store.vote(pair.pair_id, vote)
    votes = [pair.vote for pair in workspace.store.pairs(model_id)]
    wins, losses = votes.count(Vote.TRAINED), votes.count(Vote.BASELINE)
    print(f"\n学習後 {wins} / 比較元 {losses} / 同じ {votes.count(Vote.SAME)}")
    # Shown only after voting so that the numbers cannot sway the listener.
    if measured := workspace.store.measurements(model_id):
        print("\n参考の測定値（類似度は高いほど本人に近い、読み誤り率は低いほど明瞭）")
        for source, label in (("real", "本人の録音"), ("baseline", "比較元"), ("trained", "学習後")):
            print(f"  {label}: 類似度 {measured[source].similarity:.3f} / 読み誤り率 {measured[source].cer:.1%}")
    return wins > losses
