"""The guided flows: a first session that creates consent and the base voice, then rounds
that add recordings and train again."""
import shutil
import sqlite3
import struct
from pathlib import Path

import pytest

from myvoice import cli, guided, prompts, steps
from myvoice.capture import RecordingController, RecordingError
from myvoice.consent import ConsentScope, issue_grant
from myvoice.dataset import DatasetRegistry, ReviewStatus
from myvoice.steps import recording_lock
from myvoice.training import irodori
from myvoice.training import service as service_module
from myvoice.training.config import TrainingConfig
from myvoice.training.irodori import IrodoriEngine
from myvoice.training.lock import exclusive_lock
from myvoice.training.store import ModelStatus, PromotionBlocked, RunStatus, Vote
from myvoice.workspace import SPOKEN_POLICY_VERSION

from test_training import (add_recording, answers, engine, grant_consent, service, train,  # noqa: F401
                           vote_all, workspace, write_wav)


class Microphone:
    """Delivers eight seconds of sound per take, different each time."""
    takes = 0
    devices: list = []  # The device that each take was recorded with.

    def __init__(self, **kwargs):
        Microphone.devices.append(kwargs["device"])

    def start(self, on_audio, on_error):
        Microphone.takes += 1
        on_audio(struct.pack("<h", 3000 + Microphone.takes) * 48000 * 8)

    def stop(self):
        pass


@pytest.fixture
def home(tmp_path, engine, monkeypatch):
    """An empty data directory with a registered engine and a microphone."""
    space = cli.Workspace(tmp_path / "home")
    space.update_settings(engine_dir=str(engine.engine_dir), base_checkpoint=str(engine.base_checkpoint))
    monkeypatch.setattr(guided, "create_windows_recorder", lambda: RecordingController(Microphone))
    monkeypatch.setattr(cli, "create_windows_recorder", lambda: RecordingController(Microphone))
    monkeypatch.setattr(Microphone, "devices", [])
    monkeypatch.setattr(guided, "BASE_TARGET_SECONDS", 120.0)
    monkeypatch.setattr(service_module.random, "random", lambda: 0.0)  # The trained voice is always "a".
    return space


def run(space, *argv):
    return cli.main(["--home", str(space.home), *argv])


TAKE = ("r", "", "y")  # Record, stop, keep.


def test_first_session_takes_spoken_consent_and_creates_the_base_voice(home, monkeypatch, tmp_path, capsys):
    assert run(home, "improve") == 1 and run(home, "record") == 1  # Nothing works before consent.
    monkeypatch.setattr(steps, "RECOMMENDED_TRAINING_SECONDS", guided.BASE_TARGET_SECONDS)
    capsys.readouterr()
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    assert "推奨します" not in capsys.readouterr().out  # The target and the advice count alike.
    grant = home.ledger.get_active(home.grant_id())
    assert grant.policy_version == SPOKEN_POLICY_VERSION
    statement = home.registry.list_assets()[0]
    assert statement.transcript == guided.CONSENT_STATEMENT and statement.review_status is ReviewStatus.APPROVED
    assert statement.consent_grant_id == grant.grant_id
    assert len(home.registry.list_assets()) == 15  # The target stopped the session by itself.
    (model,) = home.store.models()
    assert model.status is ModelStatus.PROMOTED and home.store.pairs(model.model_id) == []
    assert run(home, "speak", "こんにちは", "--output", str(tmp_path / "hello.wav")) == 0

    capsys.readouterr()
    assert run(home, "start") == 0  # The base exists: nothing is recorded or trained again.
    assert "作成済み" in capsys.readouterr().out and len(home.store.runs()) == 1
    assert run(home, "status") == 0
    output = capsys.readouterr().out
    assert "同意: 有効" in output and model.model_id in output and "myvoice improve" in output


def test_no_consent_exists_until_the_statement_is_recorded_and_confirmed(home, monkeypatch, capsys):
    answers(monkeypatch, "n")
    assert run(home, "start") == 1  # Not the owner's own voice.
    answers(monkeypatch, "y", "r", "", "n", "q")  # Take discarded, then given up.
    assert run(home, "start") == 1
    assert home.active_grant_id() is None and home.registry.list_assets() == []
    assert list((home.home / "recordings").glob("*.wav")) == []
    assert run(home, "status") == 0
    assert "同意: まだありません" in capsys.readouterr().out


def test_first_session_can_stop_early_and_continue_later(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 3, "q")
    assert run(home, "start") == 0
    assert "足りません" in capsys.readouterr().out and home.store.runs() == []
    with recording_lock(home):  # A recording session in another window: no second one.
        assert run(home, "start") == 1
    answers(monkeypatch, *TAKE * 9, "q", "n")  # Enough to train, below the target: not yet.
    assert run(home, "start") == 0 and home.store.runs() == []
    answers(monkeypatch, "q", "y")  # No more recording; build the base from what exists.
    assert run(home, "start", "--steps", "20") == 0
    assert home.store.promoted(cli.SUBJECT_ID) is not None
    texts = [asset.transcript for asset in home.registry.list_assets()]
    assert len(texts) == 13 and len(set(texts)) == 13  # No sentence was offered twice.


def test_stopped_base_training_continues_where_it_stopped(home, monkeypatch):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "start", "--steps", "20") == 1
    assert home.store.promoted(cli.SUBJECT_ID) is None
    monkeypatch.delenv("FAKE_ENGINE")
    assert run(home, "start", "--steps", "20") == 0
    (training_run,) = home.store.runs()
    assert training_run.status is RunStatus.SUCCEEDED
    assert "RESUMED" in (home.home / "runs" / training_run.run_id / "train.log").read_text(encoding="utf-8")
    assert home.store.promoted(cli.SUBJECT_ID).run_id == training_run.run_id


def test_base_training_that_stopped_comes_before_more_recording(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 11, "q", "y")  # Below the target, built anyway.
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "start", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing is left to ask"))
    assert run(home, "start", "--steps", "20") == 0
    (training_run,) = home.store.runs()
    assert "RESUMED" in (home.home / "runs" / training_run.run_id / "train.log").read_text(encoding="utf-8")
    assert home.store.promoted(cli.SUBJECT_ID) is not None and len(home.registry.list_assets()) == 12


def test_round_training_that_stopped_comes_before_more_recording(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    answers(monkeypatch, *TAKE)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    capsys.readouterr()
    answers(monkeypatch, "a", "a")  # Only the listening test asks anything: no recording first.
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    assert "前回の学習が完了していません" in capsys.readouterr().out
    runs = home.store.runs()
    assert [r.status for r in runs] == [RunStatus.SUCCEEDED, RunStatus.SUCCEEDED]
    assert "RESUMED" in (home.home / "runs" / runs[-1].run_id / "train.log").read_text(encoding="utf-8")
    assert len(home.registry.list_assets()) == 16
    assert home.store.promoted(cli.SUBJECT_ID).run_id == runs[-1].run_id

    # With other settings the run cannot continue, but it still comes before recording.
    answers(monkeypatch, *TAKE)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    answers(monkeypatch, "a", "a")
    assert run(home, "improve", "--seconds", "8", "--steps", "20", "--batch-size", "1") == 0
    assert len(home.store.runs()) == 4 and len(home.registry.list_assets()) == 17


def test_round_survives_a_run_folder_that_was_removed_by_hand(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    answers(monkeypatch, *TAKE, "b", "b")  # The candidate loses.
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    lost = home.store.models()[-1]
    shutil.rmtree(home.home / "runs" / lost.run_id)
    capsys.readouterr()
    assert run(home, "status") == 0
    assert "myvoice improve" in capsys.readouterr().out
    answers(monkeypatch, "a", "a")  # Trains again on the recordings that the lost model had.
    assert run(home, "improve", "--no-record", "--steps", "20") == 0
    assert home.store.promoted(cli.SUBJECT_ID).model_id not in (lost.model_id,)
    assert len(home.store.models()) == 3


def test_round_adds_recordings_and_switches_only_to_a_preferred_voice(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    base = home.store.promoted(cli.SUBJECT_ID)
    with recording_lock(home):  # A recording session in another window: no second one.
        assert run(home, "improve") == 1

    answers(monkeypatch, *TAKE * 2, *"b" * 5)  # Two more takes reach 16 seconds; the base is preferred.
    assert run(home, "improve", "--seconds", "16", "--steps", "20") == 0
    assert len(home.registry.list_assets()) == 17
    second = home.store.models()[-1]
    assert second.status is ModelStatus.CANDIDATE and home.store.promoted(cli.SUBJECT_ID) == base
    assert {pair.baseline for pair in home.store.pairs(second.model_id)} == {base.model_id}
    snapshot = home.service().snapshot_of(second)
    assert len(snapshot.training) + len(snapshot.held_out) == 17  # Trained on everything so far.

    capsys.readouterr()
    assert run(home, "improve", "--no-record") == 0  # Nothing new: no third training.
    assert "変わっていません" in capsys.readouterr().out and len(home.store.models()) == 2

    answers(monkeypatch, *TAKE, *"a" * 5)
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    third = home.store.promoted(cli.SUBJECT_ID)
    assert third.model_id not in (base.model_id, second.model_id)
    assert home.store.model(base.model_id).status is ModelStatus.RETIRED
    assert run(home, "promote", base.model_id) == 0  # Going back stays possible.
    assert home.store.promoted(cli.SUBJECT_ID).model_id == base.model_id


def test_round_continues_an_unfinished_comparison_instead_of_training_again(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    answers(monkeypatch, *TAKE, "a")  # Input ends in the middle of the listening test.
    with pytest.raises(StopIteration):
        run(home, "improve", "--seconds", "8", "--steps", "20")
    candidate = home.store.models()[-1]
    pairs = home.store.pairs(candidate.model_id)
    assert [pair.vote for pair in pairs] == [Vote.TRAINED, None]
    assert run(home, "status") == 0
    assert "聞き比べ待ちの声" in capsys.readouterr().out
    answers(monkeypatch, "y", "a")  # Only the pair without an answer is asked.
    assert run(home, "improve") == 0
    assert len(home.store.models()) == 2 and home.store.promoted(cli.SUBJECT_ID) == \
        home.store.model(candidate.model_id)
    # The audio that the owner was listening to was kept, not made again.
    assert [pair.pair_id for pair in home.store.pairs(candidate.model_id)] == [pair.pair_id for pair in pairs]


def test_only_the_first_voice_is_adopted_without_a_comparison(service):
    first, second = train(service), train(service)
    service.adopt_base(first.model_id)
    with pytest.raises(PromotionBlocked, match="already in use"):
        service.adopt_base(second.model_id)
    assert service.store.promoted(cli.SUBJECT_ID).model_id == first.model_id


def test_candidate_must_be_compared_with_the_voice_in_use(service):
    first, second = train(service), train(service)
    for model in (first, second):
        service.compare(model.model_id)  # Both against the untrained engine.
        vote_all(service.store, model.model_id, Vote.TRAINED)
    service.promote(first.model_id)
    with pytest.raises(PromotionBlocked, match="compare again"):
        service.promote(second.model_id)
    service.compare(second.model_id)
    assert len(list((service.runs_dir / second.run_id).glob("comparison-*"))) == 1  # The earlier audio is gone.
    vote_all(service.store, second.model_id, Vote.TRAINED)
    assert service.promote(second.model_id).status is ModelStatus.PROMOTED


def test_base_of_a_revoked_consent_does_not_block_a_new_start(service, workspace):
    old = train(service)
    service.adopt_base(old.model_id)
    workspace.ledger.revoke(workspace.grant_id())
    assert service.current_model(cli.SUBJECT_ID) is None
    grant_consent(workspace)
    for index in range(100, 120):
        add_recording(workspace, index)
    new = train(service)
    assert service.adopt_base(new.model_id).status is ModelStatus.PROMOTED
    assert service.store.model(old.model_id).status is ModelStatus.RETIRED


def test_sentences_of_a_revoked_consent_are_offered_again(home, monkeypatch):
    answers(monkeypatch, "y", *TAKE, *TAKE, "q")
    assert run(home, "start") == 0
    first = home.registry.list_assets()[1].transcript
    home.ledger.revoke(home.grant_id())
    answers(monkeypatch, "y", *TAKE, *TAKE, "q")
    assert run(home, "start") == 0
    assert home.registry.list_assets()[-1].transcript == first


def test_round_applies_a_won_vote_that_was_interrupted_before_the_switch(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    monkeypatch.setattr(service_module.TrainingService, "promote",
                        lambda self, model_id: (_ for _ in ()).throw(KeyboardInterrupt()))
    answers(monkeypatch, *TAKE, *"a" * 5)
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 130
    monkeypatch.undo()
    candidate = home.store.models()[-1]
    assert candidate.status is ModelStatus.CANDIDATE
    capsys.readouterr()
    assert run(home, "status") == 0
    assert "切り替え待ちの声" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing is left to ask"))
    assert run(home, "improve") == 0
    assert home.store.promoted(cli.SUBJECT_ID).model_id == candidate.model_id


def test_without_an_engine_recordings_are_kept_and_the_next_step_is_named(home, monkeypatch, capsys):
    settings = (home.home / "settings.json")
    settings.unlink()
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 1
    output = capsys.readouterr()
    assert "収録は先に進められます" in output.out and "myvoice engine check" in output.err
    assert "学習します" not in output.out  # Nothing that cannot happen is announced.
    assert len(home.registry.list_assets()) == 15 and home.store.runs() == []


# Consent

def test_only_one_consent_dialogue_runs_at_a_time(home, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("no dialogue may start"))
    with recording_lock(home):  # "myvoice start" is waiting for the statement in another window.
        assert run(home, "consent", "grant") == 1 and run(home, "start") == 1
    assert "実行中" in capsys.readouterr().err and home.consents() == []


def test_statement_does_not_create_a_second_consent(home, monkeypatch):
    def take_while_consent_appears(recorder, path, **options):
        write_wav(path, 900)
        grant_consent(home)  # Given elsewhere while the statement was being read.
        return 8.0

    monkeypatch.setattr(guided, "take", take_while_consent_appears)
    answers(monkeypatch, "y", "r")
    assert run(home, "start") == 1
    assert len(home.consents()) == 1 and home.registry.list_assets() == []
    assert list((home.home / "recordings").glob("*.wav")) == []


def test_revoking_withdraws_every_consent_in_force(home, monkeypatch, capsys):
    for _ in range(2):  # Two consents in force, as left behind by an older version or a copied ledger.
        home.ledger.issue(issue_grant(
            subject_id=cli.SUBJECT_ID, scopes={ConsentScope.BASE_VOICE_TRAINING}, identity_verified=True,
            explicitly_approved=True, policy_version="test"))
    answers(monkeypatch, "y")
    assert run(home, "consent", "revoke") == 0
    assert [grant.active for grant in home.consents()] == [False, False]
    assert run(home, "status") == 0
    assert "同意: 撤回済み" in capsys.readouterr().out
    assert run(home, "consent", "revoke") == 1


def test_consent_is_read_from_the_ledger_alone(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, "q")
    assert run(home, "start") == 0
    (home.home / "settings.json").unlink()  # Lost settings must not hide a consent that is in force.
    assert run(home, "status") == 0
    assert "同意: 有効" in capsys.readouterr().out
    answers(monkeypatch, "q")
    assert run(home, "start") == 0
    assert len(home.consents()) == 1


# Recording

def test_failed_take_leaves_no_audio_and_can_be_repeated(home, monkeypatch, capsys):
    failures = [RecordingError("input overflow")]

    class Glitchy(Microphone):
        def start(self, on_audio, on_error):
            super().start(on_audio, on_error)
            if failures:
                on_error(failures.pop())

    monkeypatch.setattr(guided, "create_windows_recorder", lambda: RecordingController(Glitchy))
    answers(monkeypatch, "y", "r", "", *TAKE, "q")  # The first take of the statement fails.
    assert run(home, "start") == 0
    assert "録音に失敗しました" in capsys.readouterr().out
    assert home.active_grant_id() and len(home.registry.list_assets()) == 1
    assert len(list((home.home / "recordings").glob("*.wav"))) == 1


def test_take_that_training_cannot_use_is_repeated_on_the_spot(home, monkeypatch, capsys):
    class ForgotToStop(Microphone):
        def start(self, on_audio, on_error):
            if not Microphone.takes % 2:  # Every other take runs for over a minute.
                Microphone.takes += 1
                on_audio(struct.pack("<h", 2000) * 48000 * 61)
            else:
                super().start(on_audio, on_error)

    monkeypatch.setattr(Microphone, "takes", 0)
    monkeypatch.setattr(guided, "create_windows_recorder", lambda: RecordingController(ForgotToStop))
    answers(monkeypatch, "y", "r", "", *TAKE, "r", "", *TAKE, "q")
    assert run(home, "start") == 0
    assert capsys.readouterr().out.count("もう一度録音してください") == 2
    assert [round(asset.duration_seconds) for asset in home.registry.list_assets()] == [8, 8]
    assert len(list((home.home / "recordings").glob("*.wav"))) == 2


def test_take_made_while_consent_is_withdrawn_is_not_kept(home, monkeypatch, capsys):
    calls = []

    class Revoking(Microphone):
        def start(self, on_audio, on_error):
            super().start(on_audio, on_error)
            calls.append(1)
            if len(calls) == 3:
                home.revoke_consent()

    monkeypatch.setattr(guided, "create_windows_recorder", lambda: RecordingController(Revoking))
    answers(monkeypatch, "y", *TAKE, *TAKE * 2)
    assert run(home, "start") == 1
    assert "必要な同意がありません" in capsys.readouterr().err
    assert len(home.registry.list_assets()) == 2
    assert len(list((home.home / "recordings").glob("*.wav"))) == 2


# Recordings that training cannot use

def test_start_collects_recordings_until_training_is_possible(home, monkeypatch, tmp_path, capsys):
    answers(monkeypatch, "y", "y")
    assert run(home, "consent", "grant") == 0
    for index in range(8):  # 360 seconds, above the target, but too few clips to train on.
        write_wav(tmp_path / "long" / f"{index}.wav", 500 + index, seconds=45)
        (tmp_path / "long" / f"{index}.txt").write_text(f"長い文章その{index}です。", encoding="utf-8")
    assert run(home, "import", str(tmp_path / "long")) == 0
    answers(monkeypatch, *"a" * 8)
    assert run(home, "review") == 0

    answers(monkeypatch, "q")
    assert run(home, "start") == 0  # Recording is offered although the target length is reached.
    output = capsys.readouterr().out
    assert "以上が必要です" in output and "足りません" in output and home.store.runs() == []

    answers(monkeypatch, *TAKE * 12)  # More than needed: the session ends by itself.
    assert run(home, "start", "--steps", "20") == 0
    assert home.store.promoted(cli.SUBJECT_ID) is not None
    assert 4 <= len(home.registry.list_assets()) - 8 < 12


def test_status_counts_only_recordings_that_training_can_use(home, monkeypatch, tmp_path, capsys):
    answers(monkeypatch, "y", "y")
    assert run(home, "consent", "grant") == 0
    for index, seconds in enumerate((61, 61, 20)):
        write_wav(tmp_path / "mixed" / f"{index}.wav", 500 + index, seconds=seconds)
        (tmp_path / "mixed" / f"{index}.txt").write_text(f"文章その{index}です。", encoding="utf-8")
    assert run(home, "import", str(tmp_path / "mixed")) == 0
    answers(monkeypatch, *"a" * 3)
    assert run(home, "review") == 0
    capsys.readouterr()
    assert run(home, "status") == 0
    assert "使える録音: 20 秒" in capsys.readouterr().out
    answers(monkeypatch, "q")
    assert run(home, "start") == 0
    assert "60 秒を超える 2 件" in capsys.readouterr().out


# Consent that must not stay in force unnoticed

def test_folder_of_an_earlier_version_keeps_a_withdrawal_in_force(home, capsys):
    grant_consent(home)  # Still in force: the earlier version withdrew only the consent it had stored.
    stored = grant_consent(home)
    home.ledger.revoke(stored)
    home.update_settings(grant_id=stored)
    assert run(home, "status") == 0
    output = capsys.readouterr().out
    assert "同意: 撤回済み" in output and "その同意も撤回しました" in output
    assert home.active_grant_id() is None
    assert "grant_id" not in home.settings() and "engine_dir" in home.settings()

    kept = grant_consent(home)  # A stored consent that is in force is simply no longer stored.
    home.update_settings(grant_id=kept)
    reopened = cli.Workspace(home.home)
    assert reopened.active_grant_id() == kept and "grant_id" not in reopened.settings()
    assert "撤回しました" not in capsys.readouterr().out


def test_voice_of_a_folder_whose_withdrawal_was_lost_does_not_speak(home, monkeypatch, tmp_path, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    later = grant_consent(home)  # The earlier version: a second consent, stored and then withdrawn.
    home.ledger.revoke(later)
    home.update_settings(grant_id=later)
    capsys.readouterr()
    assert run(home, "speak", "こんにちは", "--output", str(tmp_path / "hello.wav")) == 1
    assert "同意は撤回済みです" in capsys.readouterr().err and not (tmp_path / "hello.wav").exists()


def test_unreadable_settings_do_not_stand_in_the_way_of_a_withdrawal(home, monkeypatch):
    grant_consent(home)
    (home.home / "settings.json").write_text("", encoding="utf-8")
    answers(monkeypatch, "y")
    assert run(home, "consent", "revoke") == 0
    assert cli.Workspace(home.home).active_grant_id() is None


@pytest.mark.parametrize("broken", ["register", "review"])
def test_consent_does_not_stand_when_its_statement_cannot_be_stored(home, monkeypatch, broken):
    def fail(self, *args, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(DatasetRegistry, broken, fail)  # Fails after the consent was issued.
    answers(monkeypatch, "y", *TAKE)
    assert run(home, "start") == 1
    assert home.active_grant_id() is None
    assert [grant.active for grant in home.consents()] == [False]  # Issued, then withdrawn again,
    assert home.registry.list_assets() == []  # the registration as well,
    assert list((home.home / "recordings").glob("*.wav")) == []  # and the audio is gone.


def test_consent_named_in_the_settings_of_an_earlier_version_is_not_consulted(home, monkeypatch, capsys):
    answers(monkeypatch, "y", "y")
    assert run(home, "consent", "grant") == 0
    home.update_settings(grant_id=home.grant_id())  # As the earlier version stored it.
    answers(monkeypatch, "y")
    assert run(home, "consent", "revoke") == 0
    assert home.active_grant_id() is None
    capsys.readouterr()
    assert run(home, "status") == 0
    assert "同意: 撤回済み" in capsys.readouterr().out
    assert run(home, "record") == 1 and home.registry.list_assets() == []


def test_messages_tell_a_withdrawn_consent_from_none(home, monkeypatch, capsys):
    assert run(home, "record") == 1
    assert "まだありません" in capsys.readouterr().err
    answers(monkeypatch, "y", "y")
    assert run(home, "consent", "grant") == 0
    answers(monkeypatch, "y")
    assert run(home, "consent", "revoke") == 0
    capsys.readouterr()
    assert run(home, "record") == 1
    assert "撤回済み" in capsys.readouterr().err


# What the next step is

def test_status_puts_a_stopped_training_before_the_review_of_new_recordings(home, monkeypatch, tmp_path, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    answers(monkeypatch, *TAKE)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    write_wav(tmp_path / "in" / "extra.wav", 900)
    (tmp_path / "in" / "extra.txt").write_text("取り込んだ文章です。", encoding="utf-8")
    assert run(home, "import", str(tmp_path / "in")) == 0
    capsys.readouterr()
    assert run(home, "status") == 0
    output = capsys.readouterr().out
    assert "前回の学習: 完了していません" in output and "確認待ち 1 件" in output
    # Reviewing first would change the recordings and make the training start over.
    assert output.splitlines()[-1].startswith("次にやること: myvoice improve（止まった学習から進めます")
    assert "その後で myvoice review" in output.splitlines()[-1]

    answers(monkeypatch, "a", "a")
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    capsys.readouterr()
    assert run(home, "status") == 0
    output = capsys.readouterr().out
    assert "前回の学習" not in output and output.splitlines()[-1].startswith("次にやること: myvoice review")


def test_nothing_is_started_or_suggested_while_another_window_is_training(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "start", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    error = capsys.readouterr().err
    assert "録音は保存済みです" in error and "--batch-size 1" in error  # How to go on is said.
    assert run(home, "status") == 0
    output = capsys.readouterr().out
    assert "前回の学習: 完了していません" in output
    assert output.splitlines()[-1] == "次にやること: myvoice start（止まった学習から進めます）"
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing may be asked"))
    with exclusive_lock(home.home / "runs" / "training.lock"):
        assert run(home, "status") == 0
        output = capsys.readouterr().out
        assert "実行中の処理" in output and "前回の学習" not in output
        assert "待ちます" in output.splitlines()[-1]
        assert run(home, "start", "--steps", "20") == 1
        captured = capsys.readouterr()
        assert "実行中です" in captured.err and captured.out == ""
    assert run(home, "start", "--steps", "20") == 0
    capsys.readouterr()
    with exclusive_lock(home.home / "runs" / "training.lock"):
        assert run(home, "improve") == 1
        captured = capsys.readouterr()
        assert "実行中です" in captured.err and "録音" not in captured.out


@pytest.mark.parametrize("damage", ["folder removed", "list of recordings cut off"])
def test_stopped_training_that_cannot_continue_does_not_hold_the_session_up(home, monkeypatch, capsys, damage):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "start", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    folder = home.home / "runs" / home.store.runs()[-1].run_id
    if damage == "folder removed":
        shutil.rmtree(folder)
    else:
        (folder / "snapshot.json").write_text("", encoding="utf-8")
    capsys.readouterr()
    assert run(home, "status") == 0
    assert "前回の学習" not in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing is left to ask"))
    assert run(home, "start", "--steps", "20") == 0
    assert "前回の学習が完了していません" not in capsys.readouterr().out
    assert len(home.store.runs()) == 2 and home.store.promoted(cli.SUBJECT_ID) is not None


# Rounds

def test_round_trains_again_after_a_transcript_was_corrected_but_not_for_settings_alone(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    capsys.readouterr()
    assert run(home, "improve", "--no-record", "--steps", "40") == 0
    assert "myvoice train" in capsys.readouterr().out and len(home.store.models()) == 1
    assert run(home, "train", "--steps", "40") == 0  # What that message names.
    by_hand = home.store.models()[-1]
    answers(monkeypatch, "y", "a", "a")
    assert run(home, "improve") == 0  # The round goes on with the listening test.
    assert home.store.promoted(cli.SUBJECT_ID).model_id == by_hand.model_id and len(home.store.models()) == 2

    corrected = home.registry.list_assets()[3].asset_id
    assert run(home, "set-text", corrected, "訂正した文章です。") == 0
    answers(monkeypatch, "a")
    assert run(home, "review") == 0
    answers(monkeypatch, "a", "a")
    assert run(home, "improve", "--no-record", "--steps", "20") == 0
    snapshot = home.service().snapshot_of(home.store.promoted(cli.SUBJECT_ID))
    assert len(home.store.models()) == 3
    assert "訂正した文章です。" in {item.transcript for item in snapshot.training + snapshot.held_out}


def test_round_interrupted_after_recording_does_not_ask_for_the_recordings_again(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    settings = home.settings()
    (home.home / "settings.json").unlink()  # The engine is not registered any more.
    answers(monkeypatch, *TAKE)
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 1
    assert "myvoice engine check" in capsys.readouterr().err and len(home.registry.list_assets()) == 16
    home.update_settings(**settings)
    answers(monkeypatch, "a", "a")  # Only the listening test asks: the recording of this round exists.
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    assert "収録は飛ばして学習に進みます" in capsys.readouterr().out
    assert len(home.registry.list_assets()) == 16 and len(home.store.models()) == 2


def test_recordings_added_after_a_stopped_training_are_learned_too(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    answers(monkeypatch, *TAKE)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    answers(monkeypatch, *TAKE, "q")
    assert run(home, "record") == 0
    capsys.readouterr()
    answers(monkeypatch, "a", "a")
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    assert "前回の学習が完了していません" not in capsys.readouterr().out  # That run is out of date now.
    runs = home.store.runs()
    assert [r.status for r in runs] == [RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.SUCCEEDED]
    assert "RESUMED" not in (home.home / "runs" / runs[-1].run_id / "train.log").read_text(encoding="utf-8")
    snapshot = home.service().snapshot_of(home.store.promoted(cli.SUBJECT_ID))
    assert len(snapshot.training) + len(snapshot.held_out) == 17


def test_round_makes_the_comparison_again_when_its_audio_is_gone(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    answers(monkeypatch, *TAKE, "a")  # Input ends in the middle of the listening test.
    with pytest.raises(StopIteration):
        run(home, "improve", "--seconds", "8", "--steps", "20")
    candidate = home.store.models()[-1]
    before = home.store.pairs(candidate.model_id)
    Path(before[1].trained_path).unlink()  # One file is enough: both voices must be there to compare.
    capsys.readouterr()
    answers(monkeypatch, "y", "a", "a")  # Every pair is asked again, on new audio.
    assert run(home, "improve") == 0
    assert "聞き比べるための音声を作ります" in capsys.readouterr().out
    after = home.store.pairs(candidate.model_id)
    assert {pair.pair_id for pair in after}.isdisjoint(pair.pair_id for pair in before)
    assert all(Path(path).is_file() for pair in after for path in (pair.trained_path, pair.baseline_path))
    assert home.store.promoted(cli.SUBJECT_ID).model_id == candidate.model_id


def test_round_compares_again_when_the_voice_in_use_changed_meanwhile(home, monkeypatch):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    base = home.store.promoted(cli.SUBJECT_ID)
    answers(monkeypatch, *TAKE, "a", "a")
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    second = home.store.promoted(cli.SUBJECT_ID)
    answers(monkeypatch, *TAKE, "a")  # The listening test of the third voice is left half done.
    with pytest.raises(StopIteration):
        run(home, "improve", "--seconds", "8", "--steps", "20")
    third = home.store.models()[-1]
    assert {pair.baseline for pair in home.store.pairs(third.model_id)} == {second.model_id}
    assert run(home, "promote", base.model_id) == 0  # The owner goes back to the first voice.
    answers(monkeypatch, "y", "a", "a")  # A new comparison, with the voice now in use: both pairs.
    assert run(home, "improve") == 0
    assert {pair.baseline for pair in home.store.pairs(third.model_id)} == {base.model_id}
    assert home.store.promoted(cli.SUBJECT_ID).model_id == third.model_id


def test_training_that_stopped_under_another_engine_version_starts_over(home, monkeypatch):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "start", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    monkeypatch.setattr(irodori, "SUPPORTED_COMMIT", "f" * 40)  # MyVoice and the engine were updated meanwhile.
    monkeypatch.setattr(IrodoriEngine, "version", lambda self: "f" * 40)
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing is left to ask"))
    assert run(home, "start", "--steps", "20") == 0
    stopped, fresh = home.store.runs()
    assert stopped.status is RunStatus.FAILED and fresh.status is RunStatus.SUCCEEDED
    assert "RESUMED" not in (home.home / "runs" / fresh.run_id / "train.log").read_text(encoding="utf-8")


def test_round_without_an_engine_keeps_the_recording_and_names_the_next_step(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    settings = home.home / "settings.json"
    saved = settings.read_text(encoding="utf-8")
    settings.unlink()
    capsys.readouterr()
    answers(monkeypatch, *TAKE)
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 1
    output = capsys.readouterr()
    assert "収録は先に進められます" in output.out and "myvoice engine check" in output.err
    assert "学習します" not in output.out  # Nothing that cannot happen is announced.
    assert len(home.registry.list_assets()) == 16 and len(home.store.runs()) == 1

    # The same before the audio of a listening test is made.
    settings.write_text(saved, encoding="utf-8")
    assert run(home, "train", "--steps", "20") == 0  # A candidate that was never compared.
    settings.unlink()
    capsys.readouterr()
    answers(monkeypatch, "y")
    assert run(home, "improve") == 1
    output = capsys.readouterr()
    assert "myvoice engine check" in output.err and "音声を作ります" not in output.out
    assert home.store.pairs(home.store.models()[-1].model_id) == []


def test_round_on_too_few_usable_recordings_says_so_in_words(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    for asset in home.registry.list_assets()[:10]:  # The owner takes most decisions back.
        home.registry.review(asset.asset_id, approve=False, reviewer="owner", redo=True)
    answers(monkeypatch, *TAKE, "q")
    assert run(home, "record") == 0
    capsys.readouterr()
    assert run(home, "improve", "--no-record", "--steps", "20") == 1
    error = capsys.readouterr().err
    assert "学習に使える録音が足りません" in error and "却下済み 10 件" in error
    assert "myvoice recordings" in error  # Where to see which recordings are meant.


def test_candidate_is_compared_again_after_going_back_to_an_earlier_voice(home, monkeypatch):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    base = home.store.promoted(cli.SUBJECT_ID)
    answers(monkeypatch, *TAKE, "a", "a")
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    answers(monkeypatch, *TAKE, "b", "b")  # Loses against the voice of the first round.
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 0
    latest = home.store.models()[-1]
    assert run(home, "promote", base.model_id) == 0
    answers(monkeypatch, "y", "a", "a")  # That verdict says nothing about the voice in use now.
    assert run(home, "improve", "--no-record") == 0
    assert {pair.baseline for pair in home.store.pairs(latest.model_id)} == {base.model_id}
    assert home.store.promoted(cli.SUBJECT_ID).model_id == latest.model_id


def test_chosen_microphone_is_the_one_that_records(home, monkeypatch):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20", "--mic", "3") == 0
    assert Microphone.devices == [3] * 15  # The consent statement and every sentence.
    Microphone.devices.clear()
    answers(monkeypatch, *TAKE, "a", "a")
    assert run(home, "improve", "--seconds", "8", "--steps", "20", "--mic", "5") == 0
    assert Microphone.devices == [5]
    for option in ("--mic", "--device"):  # "record --device" is the earlier spelling.
        Microphone.devices.clear()
        answers(monkeypatch, *TAKE, "q")
        assert run(home, "record", option, "4") == 0 and Microphone.devices == [4]


# A first voice made step by step

def test_first_voice_made_step_by_step_is_adopted_by_start(home, monkeypatch, capsys):
    grant_consent(home)
    for index in range(20):
        add_recording(home, index)
    assert run(home, "train", "--steps", "20") == 0
    model = home.store.models()[-1]
    assert run(home, "compare", model.model_id) == 0
    capsys.readouterr()
    answers(monkeypatch, "a", "a")
    assert run(home, "judge", model.model_id) == 0
    assert f"myvoice promote {model.model_id}" in capsys.readouterr().out  # The next step is named.
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing is left to ask"))
    assert run(home, "start", "--steps", "20") == 0
    assert home.store.promoted(cli.SUBJECT_ID).model_id == model.model_id and len(home.store.runs()) == 1


def test_first_voice_is_trained_again_when_the_candidate_lost_or_is_out_of_date(home, monkeypatch, capsys):
    grant_consent(home)
    for index in range(20):
        add_recording(home, index)
    assert run(home, "train", "--steps", "20") == 0
    lost = home.store.models()[-1]
    assert run(home, "compare", lost.model_id) == 0
    capsys.readouterr()
    answers(monkeypatch, "b", "b")
    assert run(home, "judge", lost.model_id) == 0
    assert "切り替えられません" in capsys.readouterr().out
    assert run(home, "start", "--steps", "20") == 0
    base = home.store.promoted(cli.SUBJECT_ID)
    assert len(home.store.runs()) == 2 and base.model_id != lost.model_id

    home.revoke_consent()  # A fresh start whose candidate is older than the newest recording.
    grant_consent(home)
    for index in range(30, 50):
        add_recording(home, index)
    assert run(home, "train", "--steps", "20") == 0
    add_recording(home, 50)
    assert run(home, "start", "--steps", "20") == 0
    snapshot = home.service().snapshot_of(home.store.promoted(cli.SUBJECT_ID))
    assert len(home.store.runs()) == 4 and len(snapshot.training) + len(snapshot.held_out) == 21


# Settings of a stopped training

def test_next_attempt_goes_on_with_the_settings_that_were_not_given_again(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "start", "--steps", "20", "--batch-size", "1") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    (stopped,) = home.store.runs()
    capsys.readouterr()
    assert run(home, "start") == 0  # Exactly what "status" suggests, without the options.
    output = capsys.readouterr().out
    assert "続きから進めます" in output and "--steps 20 --batch-size 1" in output
    assert [run.run_id for run in home.store.runs()] == [stopped.run_id]
    assert "RESUMED" in (home.home / "runs" / stopped.run_id / "train.log").read_text(encoding="utf-8")


def test_setting_given_for_the_next_attempt_keeps_the_others(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "oom")
    assert run(home, "start", "--steps", "20", "--seed", "3") == 1
    assert "--batch-size 1" in capsys.readouterr().err
    monkeypatch.delenv("FAKE_ENGINE")
    assert run(home, "start", "--batch-size", "1") == 0  # As the message says.
    output = capsys.readouterr().out
    assert "最初から学習します" in output and "引き継ぎます: --steps 20 --seed 3（" in output
    config = home.store.runs()[-1].config
    assert (config["max_steps"], config["seed"], config["batch_size"]) == (20, 3, 1)


def test_device_on_which_training_never_got_going_is_not_used_again(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "oom")  # Stops before the first checkpoint.
    assert run(home, "start", "--steps", "20", "--device", "cuda:9") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    capsys.readouterr()
    assert run(home, "start") == 0
    output = capsys.readouterr().out
    assert "--device cuda:9 は引き継ぎません" in output and "引き継ぎます: --steps 20（" in output
    assert [(run.config["device"], run.config["max_steps"]) for run in home.store.runs()] == \
        [("cuda:9", 20), (None, 20)]


def test_device_of_a_continued_training_also_makes_the_listening_audio(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    answers(monkeypatch, *TAKE)
    assert run(home, "improve", "--seconds", "8", "--steps", "20", "--device", "cuda:1") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    capsys.readouterr()
    used = []
    synthesize = IrodoriEngine.synthesize
    monkeypatch.setattr(IrodoriEngine, "synthesize", lambda *args, **options: (
        used.append(options["device"]), synthesize(*args, **options)))
    answers(monkeypatch, "a", "a")
    assert run(home, "improve") == 0
    output = capsys.readouterr().out
    assert "続きから進めます" in output and "--steps 20 --device cuda:1" in output
    assert len(used) == 4 and set(used) == {"cuda:1"}


def test_training_that_stopped_before_its_first_checkpoint_is_not_said_to_continue(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "oom")
    assert run(home, "start", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    capsys.readouterr()
    assert run(home, "start") == 0
    output = capsys.readouterr().out
    assert "最初から学習します" in output and "続きから進めます" not in output


def test_settings_survive_a_change_of_the_recordings(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "oom")
    assert run(home, "start", "--steps", "20", "--batch-size", "1") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    asset = next(a for a in home.registry.list_assets() if a.transcript != guided.CONSENT_STATEMENT)
    answers(monkeypatch, "r")  # What the message about a failed training suggests.
    assert run(home, "review", asset.asset_id) == 0
    capsys.readouterr()
    answers(monkeypatch, *TAKE)
    assert run(home, "start") == 0
    output = capsys.readouterr().out
    assert "最初から学習します" in output and "引き継ぎます: --steps 20 --batch-size 1（" in output
    assert (home.store.runs()[-1].config["max_steps"], home.store.runs()[-1].config["batch_size"]) == (20, 1)


def test_training_without_options_uses_the_defaults():
    parser = cli.build_parser()
    assert guided.training_config(parser.parse_args(["train"])) == TrainingConfig()
    assert guided.training_config(parser.parse_args(["train", "--preset", "quick"])).max_steps == 200
    assert guided.training_config(parser.parse_args(["train", "--preset", "thorough"])).max_steps == 3000
    assert guided.training_config(parser.parse_args(["train", "--preset", "quick", "--steps", "7"])).max_steps == 7


def test_training_whose_data_was_deleted_leaves_no_settings_behind(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    monkeypatch.setenv("FAKE_ENGINE", "oom")
    assert run(home, "start", "--steps", "20", "--batch-size", "1") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    shutil.rmtree(home.home / "runs" / home.store.runs()[-1].run_id)
    capsys.readouterr()
    assert run(home, "start", "--steps", "20") == 0
    output = capsys.readouterr().out
    assert "前回" not in output and home.store.runs()[-1].config["batch_size"] == TrainingConfig().batch_size


# Leaving and continuing a round

def test_round_that_was_left_early_asks_before_training(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    options = ("improve", "--seconds", "16", "--steps", "20")
    answers(monkeypatch, "q")  # Nothing was added: there is nothing to ask.
    assert run(home, *options) == 0
    capsys.readouterr()
    answers(monkeypatch, *TAKE, "q", "n")
    assert run(home, *options) == 0
    assert "続きから収録できます" in capsys.readouterr().out and len(home.store.runs()) == 1
    answers(monkeypatch, *TAKE, "a", "a")  # The rest of the round: one more sentence, then the vote.
    assert run(home, *options) == 0
    assert "今回の追加録音: 8 / 16 秒" in capsys.readouterr().out and len(home.store.models()) == 2
    answers(monkeypatch, *TAKE, "q", "y", "a", "a")  # Less than intended, on purpose.
    assert run(home, *options) == 0
    assert len(home.store.models()) == 3


def test_round_with_every_sentence_read_points_to_importing(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    read = {asset.transcript for asset in home.registry.list_assets()}
    left = [prompt for prompt in prompts.PROMPT_BANK if prompt.text not in read][:2]
    bank = tuple(p for p in prompts.PROMPT_BANK if p.text in read) + tuple(left)
    monkeypatch.setattr(prompts, "PROMPT_BANK", bank)
    monkeypatch.setattr(steps, "PROMPT_BANK", bank)
    capsys.readouterr()
    answers(monkeypatch, "s", "s")
    assert run(home, "record") == 0
    output = capsys.readouterr().out
    assert "飛ばした文章だけです" in output and "すべて収録済み" not in output
    answers(monkeypatch, *TAKE, *TAKE, "a", "a")  # Less than the target, but no more sentence could be read.
    assert run(home, "improve", "--steps", "20") == 0
    assert "すべて収録済みです" in capsys.readouterr().out and len(home.store.models()) == 2
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing is left to ask"))
    assert run(home, "improve", "--steps", "20") == 0
    output = capsys.readouterr().out
    assert "myvoice import" in output and "myvoice improve で録音するか" not in output


def test_stopped_training_comes_before_a_comparison_that_was_given_up(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    options = ("improve", "--seconds", "8", "--steps", "20")
    answers(monkeypatch, *TAKE, "a")  # The listening test is left...
    with pytest.raises(StopIteration):
        run(home, *options)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    answers(monkeypatch, "n", *TAKE)  # ...and given up for more recordings, whose training stops.
    assert run(home, *options) == 1
    monkeypatch.delenv("FAKE_ENGINE")
    capsys.readouterr()
    assert run(home, "status") == 0
    assert "止まった学習から進めます" in capsys.readouterr().out.splitlines()[-1]
    answers(monkeypatch, "a", "a")  # Only the new voice is judged; nothing is asked about the old one.
    assert run(home, *options) == 0
    assert "続きから進めます" in capsys.readouterr().out
    assert len(home.store.runs()) == 3 and home.store.promoted(cli.SUBJECT_ID) == home.store.models()[-1]


def test_won_comparison_comes_before_a_stopped_training(home, monkeypatch, tmp_path, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    assert run(home, "train", "--steps", "20") == 0
    candidate = home.store.models()[-1]
    assert run(home, "compare", candidate.model_id) == 0
    vote_all(home.store, candidate.model_id, Vote.TRAINED)
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "train", "--steps", "30") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    capsys.readouterr()
    write_wav(tmp_path / "more.wav", 2500)
    (tmp_path / "more.txt").write_text("追加の文章です。", encoding="utf-8")
    assert run(home, "import", str(tmp_path / "more.wav")) == 0
    capsys.readouterr()
    assert run(home, "status") == 0  # Reviewing now would make the stopped training start over.
    assert "前回選んだ声への切り替え" in capsys.readouterr().out.splitlines()[-1]
    assert run(home, "improve") == 0  # And that is what happens.
    assert home.store.promoted(cli.SUBJECT_ID).model_id == candidate.model_id


def test_voice_finished_with_resume_is_judged_and_not_trained_again(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14)
    assert run(home, "start", "--steps", "20") == 0
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    answers(monkeypatch, *TAKE)
    assert run(home, "improve", "--seconds", "8", "--steps", "20") == 1
    stopped = home.store.runs()[-1].run_id
    monkeypatch.setenv("FAKE_ENGINE", "oom")
    assert run(home, "improve", "--batch-size", "8") == 1  # A failed attempt with other settings...
    monkeypatch.delenv("FAKE_ENGINE")
    assert run(home, "train", "--resume", stopped) == 0  # ...and back to the one that got further.
    runs = home.store.runs()
    capsys.readouterr()
    assert run(home, "status") == 0
    assert "聞き比べから続けます" in capsys.readouterr().out.splitlines()[-1]
    answers(monkeypatch, "y", "a", "a")
    assert run(home, "improve") == 0
    assert home.store.runs() == runs
    assert home.store.promoted(cli.SUBJECT_ID).model_id == f"voice-{stopped}"


def test_start_continues_the_stopped_training_it_announces(home, monkeypatch, capsys):
    answers(monkeypatch, "y", *TAKE, *TAKE * 14, "q")
    monkeypatch.setenv("FAKE_ENGINE", "oom")
    assert run(home, "start", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    assert run(home, "train", "--steps", "20") == 0  # Step by step: one voice, then a longer training.
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    assert run(home, "train", "--steps", "40") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    capsys.readouterr()
    assert run(home, "start") == 0
    assert "その学習から進めます" in capsys.readouterr().out
    assert home.store.promoted(cli.SUBJECT_ID).run_id == home.store.runs()[-1].run_id


# A voice whose recordings cannot be found

def test_voice_whose_recordings_were_moved_is_not_reported_as_missing(home, monkeypatch, tmp_path, capsys):
    source, moved = tmp_path / "wav", tmp_path / "elsewhere"
    for index in range(20):
        write_wav(source / f"voice{index:02d}.wav", 1000 + index)
        (source / f"voice{index:02d}.txt").write_text(f"文章その{index}です。", encoding="utf-8")
    answers(monkeypatch, "y", "y", *"a" * 20)
    assert run(home, "consent", "grant") == run(home, "import", str(source)) == run(home, "review") == 0
    assert run(home, "start", "--steps", "20") == 0
    voice = home.store.promoted(cli.SUBJECT_ID)
    source.rename(moved)
    capsys.readouterr()

    assert run(home, "status") == 0
    output = capsys.readouterr().out
    assert f"使用中の声: {voice.model_id}" in output and "まだありません" not in output
    assert output.splitlines()[-1].startswith("次にやること: myvoice import")
    speech = tmp_path / "hello.wav"
    for command in (["speak", "こんにちは", "--output", str(speech)], ["improve"]):
        assert run(home, *command) == 1
        error = capsys.readouterr().err
        assert "myvoice import" in error and voice.model_id in error and "まだありません" not in error
    answers(monkeypatch, "n")  # Nothing is recorded or trained before the owner decided to start over.
    assert run(home, "start", "--steps", "20") == 0
    assert "myvoice import" in capsys.readouterr().out and len(home.store.runs()) == 1

    assert run(home, "import", str(moved)) == 0  # What the messages say is all it takes.
    assert run(home, "speak", "こんにちは", "--output", str(speech)) == 0 and speech.is_file()
    assert run(home, "status") == 0
    assert "次にやること: myvoice improve" in capsys.readouterr().out

    for index in range(20):  # Other audio in the same place is not what the voice was made from.
        write_wav(moved / f"voice{index:02d}.wav", 3000 + index)
        write_wav(source / f"voice{index:02d}.wav", 1000 + index)
    assert run(home, "speak", "こんにちは", "--output", str(tmp_path / "again.wav")) == 1
    assert "myvoice import" in capsys.readouterr().err
    assert run(home, "import", str(source)) == 0
    assert run(home, "speak", "こんにちは", "--output", str(tmp_path / "again.wav")) == 0


@pytest.mark.parametrize("failure", ["crash", "oom"])  # With a checkpoint, and before the first one.
def test_stopped_training_goes_on_after_its_recordings_were_moved(home, monkeypatch, tmp_path, capsys, failure):
    source, moved = tmp_path / "wav", tmp_path / "elsewhere"
    for index in range(20):
        write_wav(source / f"voice{index:02d}.wav", 1000 + index)
        (source / f"voice{index:02d}.txt").write_text(f"文章その{index}です。", encoding="utf-8")
    answers(monkeypatch, "y", "y", *"a" * 20)
    assert run(home, "consent", "grant") == run(home, "import", str(source)) == run(home, "review") == 0
    monkeypatch.setenv("FAKE_ENGINE", failure)
    assert run(home, "start", "--steps", "20") == 1
    monkeypatch.delenv("FAKE_ENGINE")
    source.rename(moved)
    assert run(home, "import", str(moved)) == 0
    capsys.readouterr()
    assert run(home, "start") == 0
    output = capsys.readouterr().out
    assert "違うため" not in output and ("続きから進めます" in output) == (failure == "crash")
    (only,) = home.store.runs()
    assert home.store.promoted(cli.SUBJECT_ID).run_id == only.run_id
    if failure == "oom":  # Prepared again, from where the recordings are now.
        assert str(moved) in (home.home / "runs" / only.run_id / "source.jsonl").read_text(encoding="utf-8")


def test_microphone_that_hears_nothing_is_named_in_words(home, monkeypatch, capsys):
    class Muted(Microphone):
        def start(self, on_audio, on_error):
            on_audio(struct.pack("<h", 3) * 48000 * 8)

    monkeypatch.setattr(guided, "create_windows_recorder", lambda: RecordingController(Muted))
    answers(monkeypatch, "y", *TAKE, "q")
    assert run(home, "start") == 0
    output = capsys.readouterr().out
    assert output.count("音がほとんど入っていません") == 1  # Once per take, the statement included.
    assert "マイクのミュート" in output and "recording_level" not in output
