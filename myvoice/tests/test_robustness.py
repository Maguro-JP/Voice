"""Mistakes and races that must not cost the owner any data, and inputs that must not stop a command."""
import re
import shutil
import struct
import sys
import types
from pathlib import Path

import pytest

from myvoice import audio_quality, cli, steps
from myvoice import workspace as workspace_module
from myvoice.audio_quality import inspect_wav
from myvoice.capture import RecordingController, RecordingError, RecordingState
from myvoice.consent import ConsentError
from myvoice.dataset import ReviewStatus
from myvoice.erasure import DataEraser
from myvoice.steps import recording_lock
from myvoice.training import irodori
from myvoice.training.irodori import IrodoriEngine
from myvoice.training.lock import TrainingInProgress, exclusive_lock
from myvoice.training.snapshot import DatasetSnapshot, build_snapshot, select_recordings
from myvoice.training.store import ModelStatus, RunStatus, Vote

from test_training import (add_recording, answers, engine, grant_consent, service, train,  # noqa: F401
                           vote_all, workspace, write_wav)


def run(space, *argv):
    return cli.main(["--home", str(space.home), *argv])


def eraser(space):
    return DataEraser(registry=space.registry, store=space.store, recordings_dir=space.home / "recordings",
                      runs_dir=space.home / "runs", recording_lock=space.home / "recording.lock")


# Deletion

def test_deletion_lists_an_edited_take_whose_original_was_imported_again(service, workspace, tmp_path):
    take, backup = workspace.home / "recordings" / "clip-003.wav", tmp_path / "backup" / "clip-003.wav"
    backup.parent.mkdir()
    shutil.copy(take, backup)
    write_wav(take, 9000)
    assert not eraser(workspace).plan().unregistered  # Changed, but still the file that is registered.
    assert run(workspace, "import", str(backup)) == 0
    workspace.revoke_consent()
    plan = eraser(workspace).plan()
    assert [asset.asset_id for asset in plan.external] == ["clip-003"] and len(plan.recordings) == 19
    assert plan.unregistered == (take,)
    eraser(workspace).erase(plan)
    assert not list(take.parent.glob("*.wav")) and backup.is_file()


def test_deletion_keeps_a_file_that_an_active_consent_uses_again(workspace, monkeypatch):
    old = add_recording(workspace, 1)
    path = Path(workspace.registry.get(old).local_path)
    workspace.ledger.revoke(workspace.grant_id())
    grant_consent(workspace)
    assert run(workspace, "import", str(path.parent)) == 0
    answers(monkeypatch, "y", "削除")
    assert run(workspace, "delete-data") == 0
    (asset,) = workspace.registry.list_assets()
    assert asset.asset_id != old and Path(asset.local_path) == path and path.is_file()


def test_deletion_after_moving_the_data_folder_spares_registered_recordings(workspace, tmp_path, capsys):
    add_recording(workspace, 1)
    moved = tmp_path / "moved"
    shutil.move(workspace.home, moved)
    (path,) = (moved / "recordings").glob("*.wav")
    for change in (lambda: None, lambda: write_wav(path, 9000)):  # Edited since: still that recording.
        change()
        capsys.readouterr()
        assert cli.main(["--home", str(moved), "delete-data"]) == 0
        assert "対象はありません" in capsys.readouterr().out and path.is_file()


def test_deletion_keeps_files_that_were_shown_as_kept(workspace):
    old = add_recording(workspace, 1)
    path = Path(workspace.registry.get(old).local_path)
    workspace.revoke_consent()
    grant_consent(workspace)
    assert run(workspace, "import", str(path.parent)) == 0  # The same file, under the new consent.
    plan = eraser(workspace).plan()
    assert [a.asset_id for a in plan.external] == [old] and plan.recordings == ()
    workspace.revoke_consent()  # By now, nothing in force needs the file any more.
    done = eraser(workspace).erase(plan)
    assert [a.asset_id for a in done.external] == [old] and done.recordings == ()
    (left,) = workspace.registry.list_assets()
    assert left.asset_id != old and path.is_file()  # The owner confirmed "metadata only".


def test_deletion_says_when_it_did_less_than_was_confirmed(workspace, monkeypatch, capsys):
    old = add_recording(workspace, 1)
    path = Path(workspace.registry.get(old).local_path)
    workspace.revoke_consent()
    replies = iter(["y", "削除"])

    def answer(question=""):
        reply = next(replies)
        if reply == "削除":  # Meanwhile, in another window: a new consent takes the file into use.
            grant_consent(workspace)
            assert run(workspace, "import", str(path.parent)) == 0
        return reply

    monkeypatch.setattr("builtins.input", answer)
    assert run(workspace, "delete-data") == 0
    assert "もう一度 myvoice delete-data" in capsys.readouterr().out
    (asset,) = workspace.registry.list_assets()
    assert asset.asset_id != old and path.is_file()
    answers(monkeypatch, "y", "削除")
    capsys.readouterr()
    assert run(workspace, "delete-data") == 0  # Nothing is left to delete, and nothing is said about changes.
    assert "対象はありません" in capsys.readouterr().out


def test_deletion_skips_what_became_needed_after_the_list_was_shown(workspace):
    take = write_wav(workspace.home / "recordings" / "take.wav", 700)
    plan = eraser(workspace).plan()
    assert plan.unregistered == (take,)
    workspace.registry.register(take, asset_id="take", subject_id=cli.SUBJECT_ID, duration_seconds=8,
                                sample_rate_hz=16000, consent_grant_id=workspace.grant_id(),
                                transcript="採用した録音です。")
    assert eraser(workspace).erase(plan).empty and take.is_file()


def test_deletion_waits_for_recording_and_comparison_to_finish(service, workspace):
    orphan = write_wav(workspace.home / "recordings" / "orphan.wav", 500)
    plan = eraser(workspace).plan()
    for lock in (recording_lock(workspace), exclusive_lock(service.runs_dir / "training.lock")):
        with lock, pytest.raises(TrainingInProgress):
            eraser(workspace).erase(plan)
    assert orphan.is_file()
    model = train(service)
    with exclusive_lock(service.runs_dir / "training.lock"):
        for busy in (service.compare, service.measure):
            with pytest.raises(TrainingInProgress):
                busy(model.model_id)
    assert service.store.pairs(model.model_id) == []


def test_busy_message_is_shown_without_traceback(workspace, capsys):
    with recording_lock(workspace):
        assert run(workspace, "record") == 1
    assert "実行中です" in capsys.readouterr().err


# Consent during synthesis

def test_revoking_consent_during_a_comparison_stops_it_and_keeps_nothing(service, workspace):
    model = train(service)
    made = []

    def revoke_after_the_first_pair(done, total):
        made.append(done)
        if done == 1:
            workspace.revoke_consent()

    with pytest.raises(ConsentError):
        service.compare(model.model_id, on_pair=revoke_after_the_first_pair)
    assert made == [1]  # The second pair was never synthesized.
    assert service.store.pairs(model.model_id) == []
    assert list((service.runs_dir / model.run_id).glob("comparison-*")) == []


def test_interrupted_comparison_leaves_no_audio_behind(service):
    model = train(service)

    def stop(done, total):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        service.compare(model.model_id, on_pair=stop)
    assert service.store.pairs(model.model_id) == []
    assert list((service.runs_dir / model.run_id).glob("comparison-*")) == []


# Lost or moved recordings

def test_voice_keeps_speaking_and_can_be_replaced_after_a_recording_is_lost(service, workspace, tmp_path):
    base = train(service)
    service.adopt_base(base.model_id)
    first = service.snapshot_of(base).training[0]
    Path(first.path).unlink()
    service.speak(base, "こんにちは", tmp_path / "hello.wav")
    assert (tmp_path / "hello.wav").is_file()
    candidate = train(service)
    service.compare(candidate.model_id)
    assert {pair.baseline for pair in service.store.pairs(candidate.model_id)} == {base.model_id}
    held_out = service.snapshot_of(candidate).held_out
    Path(held_out[0].path).unlink()
    with pytest.raises(ValueError, match="fewer than two"):
        service.measure(candidate.model_id)  # With one real recording there is nothing to compare it to.


def test_voice_without_any_readable_recording_reports_it_and_allows_a_new_base(service, workspace, tmp_path):
    base = train(service)
    service.adopt_base(base.model_id)
    for item in service.snapshot_of(base).training:
        Path(item.path).unlink()
    for index in range(40, 60):
        add_recording(workspace, index)
    with pytest.raises(ValueError, match="can be read any more"):
        service.speak(base, "こんにちは", tmp_path / "hello.wav")
    assert service.voice_in_use(cli.SUBJECT_ID) is None
    new = train(service)
    assert service.adopt_base(new.model_id).status is ModelStatus.PROMOTED


def test_comparison_stays_usable_when_measuring_is_impossible(service, workspace, capsys):
    model = train(service)
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    for item in service.snapshot_of(model).held_out:
        Path(item.path).unlink()
    assert run(workspace, "compare", model.model_id) == 0
    assert "測定できませんでした" in capsys.readouterr().out and service.store.pairs(model.model_id)


# Import

def test_import_skips_unreadable_files_and_takes_the_rest(workspace, tmp_path, capsys):
    source = tmp_path / "source"
    write_wav(source / "d-good.wav", 1200)
    (source / "a-empty.wav").write_bytes(b"")
    data = struct.pack("<h", 5) * 16000
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + \
        struct.pack("<IHHIIHH", 16, 3, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", len(data))
    (source / "b-float.wav").write_bytes(header + data)
    cut = write_wav(source / "c-cut.wav", 900).read_bytes()
    (source / "c-cut.wav").write_bytes(cut[:len(cut) // 2])
    for name in ("a-empty.wav", "b-float.wav", "c-cut.wav"):
        with pytest.raises(ValueError):
            inspect_wav(source / name)
    assert run(workspace, "import", str(source)) == 0
    assert [a.asset_id for a in workspace.registry.list_assets()] == ["d-good"]
    output = capsys.readouterr()
    assert output.out.count("取り込めませんでした") == 3 and "Traceback" not in output.err


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp932", "utf-16"])
def test_import_reads_transcripts_saved_by_windows_editors(workspace, tmp_path, encoding):
    write_wav(tmp_path / "voice.wav", 1100)
    (tmp_path / "voice.txt").write_text("今日は良い天気です。\n", encoding=encoding)
    assert run(workspace, "import", str(tmp_path)) == 0
    assert workspace.registry.get("voice").transcript == "今日は良い天気です。"


def test_import_tells_audio_apart_by_content_not_by_name(workspace, tmp_path, capsys):
    first, second = tmp_path / "day1", tmp_path / "day2"
    write_wav(first / "001.wav", 1000)
    write_wav(second / "001.wav", 2000)
    assert run(workspace, "import", str(first)) == 0 and run(workspace, "import", str(second)) == 0
    assets = workspace.registry.list_assets()
    assert len(assets) == 2 and len({a.sha256 for a in assets}) == 2
    assert run(workspace, "import", str(second)) == 0  # Repeating an import adds nothing.
    assert len(workspace.registry.list_assets()) == 2

    (first / "001.txt").write_text("後から足した台詞です。", encoding="utf-8")
    shutil.move(first, tmp_path / "archive")
    assert run(workspace, "import", str(tmp_path / "archive")) == 0
    asset = workspace.registry.get("001")
    assert asset.transcript == "後から足した台詞です。" and Path(asset.local_path).is_file()
    assert len(workspace.registry.list_assets()) == 2


# Review

def test_a_mistaken_review_can_be_taken_back(workspace, monkeypatch, capsys):
    asset_id = add_recording(workspace, 1, approve=False)
    answers(monkeypatch, "r")
    assert run(workspace, "review") == 0
    assert workspace.registry.get(asset_id).review_status is ReviewStatus.REJECTED
    capsys.readouterr()
    assert run(workspace, "set-text", asset_id, "文章その1です。") == 0
    assert f'myvoice review "{asset_id}"' in capsys.readouterr().out
    for reply in "sq":  # Looking without deciding changes nothing.
        answers(monkeypatch, reply)
        assert run(workspace, "review", asset_id) == 0
        assert workspace.registry.get(asset_id).review_status is ReviewStatus.REJECTED
    for _ in range(2):  # Repeating a decision adds nothing.
        answers(monkeypatch, "a")
        assert run(workspace, "review", asset_id) == 0
        assert workspace.registry.get(asset_id).review_status is ReviewStatus.APPROVED
    assert [event["status"] for event in workspace.registry.review_events(asset_id)][-2:] == ["rejected", "approved"]
    assert run(workspace, "review", "no-such-recording") == 1


def test_messages_name_the_consent_and_the_voice_in_use(service, workspace, tmp_path, capsys):
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    model = train(service)
    service.adopt_base(model.model_id)
    assert run(workspace, "promote", model.model_id) == 0
    assert "既に使用中" in capsys.readouterr().out
    assert run(workspace, "speak", "こんにちは", "--output", str(tmp_path / "hello.wav")) == 0
    capsys.readouterr()
    assert run(workspace, "speak", "こんにちは", "--output", str(tmp_path / "hello.wav")) == 1
    assert "既にあります" in capsys.readouterr().err  # Said in words, not with a bare path.
    workspace.revoke_consent()
    assert run(workspace, "speak", "こんにちは", "--output", str(tmp_path / "again.wav")) == 1
    assert "同意は撤回済みです" in capsys.readouterr().err


def test_missing_engine_is_reported_in_plain_words(workspace, tmp_path, capsys):
    for index in range(20):
        add_recording(workspace, index)
    for command in (["train"], ["speak", "こんにちは", "--output", str(tmp_path / "hello.wav")]):
        assert run(workspace, *command) in (1,)
    errors = capsys.readouterr().err
    assert errors.count("myvoice engine setup") >= 1 and "not ready" not in errors


def test_microphone_and_computing_device_cannot_be_mixed_up(capsys):
    parser = cli.build_parser()
    assert parser.parse_args(["record", "--mic", "3"]).mic == 3
    assert parser.parse_args(["record", "--device", "3"]).mic == 3  # The earlier spelling still works.
    assert parser.parse_args(["start", "--mic", "3", "--device", "cuda:1"]).device == "cuda:1"
    for command in (["start"], ["improve"], ["train"], ["speak", "こんにちは", "--output", "x.wav"]):
        with pytest.raises(SystemExit):
            parser.parse_args([*command, "--device", "2"])
        assert "--mic" in capsys.readouterr().err


# Paths

def test_training_works_in_a_folder_with_brackets_and_leaves_no_transcript_cache(tmp_path, engine):
    from myvoice.training.service import TrainingService
    space = cli.Workspace(tmp_path / "[声] data")
    grant_consent(space)
    for index in range(20):
        add_recording(space, index)
    trainer = TrainingService(registry=space.registry, store=space.store, engine=engine,
                              runs_dir=space.home / "runs")
    model = train(trainer)
    assert not (trainer.runs_dir / "_c").exists()
    assert not (trainer.runs_dir / model.run_id / "cache").exists()


# Consent that is withdrawn, or was never complete

def test_consent_is_not_given_twice_from_the_command(workspace, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("no dialogue may start"))
    assert run(workspace, "consent", "grant") == 1
    assert "既に有効" in capsys.readouterr().err and len(workspace.consents()) == 1


def test_consent_can_be_withdrawn_while_recording_and_training_run(workspace, monkeypatch):
    answers(monkeypatch, "y")
    with recording_lock(workspace), exclusive_lock(workspace.home / "runs" / "training.lock"):
        assert run(workspace, "consent", "revoke") == 0
    assert workspace.active_grant_id() is None


def test_recordings_of_a_withdrawn_consent_are_not_offered_for_review(workspace, monkeypatch, capsys):
    add_recording(workspace, 1, approve=False)
    workspace.revoke_consent()
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing is left to review"))
    assert run(workspace, "review") == 0
    assert "確認待ちの録音はありません" in capsys.readouterr().out
    assert run(workspace, "status") == 0
    assert "確認待ち" not in capsys.readouterr().out


def test_measuring_and_adopting_need_consent(service, workspace):
    model = train(service)
    service.compare(model.model_id)
    workspace.revoke_consent()
    with pytest.raises(ConsentError):
        service.measure(model.model_id)
    assert service.store.measurements(model.model_id) == {}
    with pytest.raises(ConsentError):
        service.adopt_base(model.model_id)
    assert service.store.promoted(cli.SUBJECT_ID) is None


def test_consent_withdrawn_at_the_end_of_training_leaves_no_model(service, workspace, monkeypatch):
    real = IrodoriEngine.train

    def train_then_revoke(self, *args, **kwargs):
        artifact = real(self, *args, **kwargs)
        workspace.revoke_consent()  # After the last step, before the model is registered.
        return artifact

    monkeypatch.setattr(IrodoriEngine, "train", train_then_revoke)
    with pytest.raises(ConsentError):
        train(service)
    assert service.store.models() == []
    assert service.store.runs()[-1].status is RunStatus.CANCELLED


def test_consent_withdrawn_during_the_last_pair_leaves_no_comparison(service, workspace):
    model = train(service)

    def revoke_after_the_last_pair(done, total):
        if done == total:
            workspace.revoke_consent()

    with pytest.raises(ConsentError):
        service.compare(model.model_id, on_pair=revoke_after_the_last_pair)
    assert service.store.pairs(model.model_id) == []
    assert list((service.runs_dir / model.run_id).glob("comparison-*")) == []


def test_comparison_stops_when_only_the_voice_in_use_loses_its_consent(service, workspace):
    base = train(service)
    service.adopt_base(base.model_id)
    first = workspace.grant_id()
    second = grant_consent(workspace)  # A second consent in force, as an earlier version could leave behind.
    for asset in workspace.registry.list_assets():  # The owner takes back every earlier decision...
        workspace.registry.review(asset.asset_id, approve=False, reviewer="owner", redo=True)
    for index in range(100, 120):  # ...and records anew, under the newer consent.
        add_recording(workspace, index)
    candidate = train(service)
    assert service.snapshot_of(candidate).grant_ids == (second,)
    assert service.voice_in_use(cli.SUBJECT_ID).model_id == base.model_id
    made = []

    def revoke_the_older_consent(done, total):
        made.append(done)
        if done == 1:
            workspace.ledger.revoke(first)

    with pytest.raises(ConsentError):
        service.compare(candidate.model_id, on_pair=revoke_the_older_consent)
    assert made == [1]  # The voice in use did not speak again.
    assert service.store.pairs(candidate.model_id) == []
    assert list((service.runs_dir / candidate.run_id).glob("comparison-*")) == []


def test_comparison_without_consent_does_not_reach_the_engine(service, workspace, monkeypatch):
    model = train(service)
    workspace.revoke_consent()
    monkeypatch.setattr(IrodoriEngine, "synthesize",
                        lambda *args, **kwargs: pytest.fail("the engine must not be asked"))
    with pytest.raises(ConsentError):
        service.compare(model.model_id)
    assert list((service.runs_dir / model.run_id).glob("comparison-*")) == []


def test_speech_that_is_complete_only_after_a_withdrawal_is_not_kept(service, workspace, monkeypatch, tmp_path):
    model = train(service)
    service.adopt_base(model.model_id)
    supervised = irodori.run_supervised

    def withdraw_at_the_end(*args, **kwargs):
        supervised(*args, **kwargs)
        workspace.revoke_consent()  # After the last check that runs beside the engine.

    monkeypatch.setattr(irodori, "run_supervised", withdraw_at_the_end)
    with pytest.raises(ConsentError):
        service.speak(model, "こんにちは", tmp_path / "hello.wav")
    assert not (tmp_path / "hello.wav").exists()


def test_withdrawal_during_an_import_ends_it(workspace, tmp_path, monkeypatch, capsys):
    write_wav(tmp_path / "in" / "voice.wav", 1100)
    inspect = workspace_module.inspect_wav

    def withdraw_meanwhile(path):
        workspace.revoke_consent()  # Between the check of the consent and the registration.
        return inspect(path)

    monkeypatch.setattr(workspace_module, "inspect_wav", withdraw_meanwhile)
    assert run(workspace, "import", str(tmp_path / "in")) == 1  # Not reported as an unreadable file.
    output = capsys.readouterr()
    assert "必要な同意がありません" in output.err and "取り込めませんでした" not in output.out
    assert workspace.registry.list_assets() == []


def test_withdrawn_consent_is_named_wherever_a_voice_is_used(service, workspace, tmp_path, monkeypatch, capsys):
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    base = train(service)
    service.adopt_base(base.model_id)
    candidate = train(service)
    service.compare(candidate.model_id)
    workspace.revoke_consent()
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing may be asked"))
    for command in (["promote", base.model_id],  # In use before the withdrawal: not "already in use".
                    ["judge", candidate.model_id],
                    ["speak", "こんにちは", "--model", base.model_id, "--output", str(tmp_path / "a.wav")]):
        assert run(workspace, *command) == 1
        output = capsys.readouterr()
        assert "必要な同意がありません" in output.err and output.out == ""
    assert not (tmp_path / "a.wav").exists()


def test_model_whose_training_data_is_gone_is_reported_in_plain_words(service, workspace, tmp_path, capsys):
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    model = train(service)
    service.adopt_base(model.model_id)
    shutil.rmtree(service.runs_dir / model.run_id)
    assert run(workspace, "speak", "こんにちは", "--output", str(tmp_path / "a.wav")) == 1
    error = capsys.readouterr().err
    assert "myvoice start" in error and "Errno" not in error  # No voice is in use any more.
    for command in (["compare", model.model_id], ["judge", model.model_id], ["promote", model.model_id],
                    ["speak", "こんにちは", "--model", model.model_id, "--output", str(tmp_path / "a.wav")]):
        assert run(workspace, *command) == 1
        error = capsys.readouterr().err
        assert "学習データが残っていない" in error and "myvoice models" in error and "Errno" not in error


# Recording that cannot start

def test_recording_that_cannot_start_leaves_no_file_and_releases_the_microphone(tmp_path):
    released = []

    class Microphone:
        def __init__(self, **kwargs):
            pass

        def start(self, on_audio, on_error):
            raise RecordingError("the microphone could not be started")

        def stop(self):
            released.append(True)

    recorder = RecordingController(Microphone)
    with pytest.raises(RecordingError):
        recorder.start(tmp_path / "take.wav")
    assert not (tmp_path / "take.wav").exists() and released == [True]
    assert recorder.state is RecordingState.IDLE


def test_microphone_that_cannot_be_opened_ends_the_command_with_advice(workspace, monkeypatch, capsys):
    class PortAudioError(Exception):  # The error type of the audio library: not one of MyVoice.
        pass

    class Stream:
        def __init__(self, **kwargs):
            if kwargs["device"] == 99:
                raise PortAudioError("Error querying device 99")

        def start(self):
            raise PortAudioError("Error starting stream")

        def stop(self):
            pass

        def close(self):
            pass

    def no_devices():
        raise PortAudioError("Error querying devices")

    library = types.ModuleType("sounddevice")
    library.PortAudioError, library.RawInputStream, library.query_devices = PortAudioError, Stream, no_devices
    monkeypatch.setitem(sys.modules, "sounddevice", library)
    for option, message in ((["--mic", "99"], "Error querying device 99"), ([], "Error starting stream")):
        answers(monkeypatch, "r")
        assert run(workspace, "record", *option) == 1
        error = capsys.readouterr().err
        assert message in error and "--mic" in error and "myvoice devices" in error
        assert list((workspace.home / "recordings").glob("*.wav")) == []
    assert run(workspace, "devices") == 1
    assert "マイクを使えませんでした（Error querying devices）" in capsys.readouterr().err

    monkeypatch.setitem(sys.modules, "sounddevice", None)  # The optional package is not installed.
    answers(monkeypatch, "r")
    assert run(workspace, "record") == 1
    assert ".[audio]" in capsys.readouterr().err


def test_interrupted_recording_discards_the_take(workspace, monkeypatch):
    class Microphone:
        def __init__(self, **kwargs):
            pass

        def start(self, on_audio, on_error):
            on_audio(struct.pack("<h", 3000) * 96000)

        def stop(self):
            pass

    recorder = RecordingController(Microphone)
    answers(monkeypatch, "r")  # Input ends while the take is still being recorded.
    with pytest.raises(StopIteration):
        cli.record(workspace, cli.build_parser().parse_args(["record"]), recorder)
    assert recorder.state is RecordingState.IDLE
    assert list((workspace.home / "recordings").glob("*.wav")) == []


# What appears after the list of a deletion was shown

def test_deletion_leaves_a_recording_that_appeared_after_the_list_was_shown(workspace):
    first = write_wav(workspace.home / "recordings" / "first.wav", 700)
    plan = eraser(workspace).plan()
    late = write_wav(workspace.home / "recordings" / "late.wav", 701)  # Not in the list that was confirmed.
    done = eraser(workspace).erase(plan)
    assert done.unregistered == (first,) and not first.exists() and late.is_file()


def test_deletion_leaves_a_run_that_became_deletable_after_the_list_was_shown(service, workspace):
    model = train(service)
    orphan = write_wav(workspace.home / "recordings" / "orphan.wav", 700)
    plan = eraser(workspace).plan()
    assert plan.run_ids == () and plan.unregistered == (orphan,)
    workspace.revoke_consent()  # After the list was shown: the run was never offered for deletion.
    done = eraser(workspace).erase(plan)
    assert done.run_ids == () and (service.runs_dir / model.run_id / "snapshot.json").is_file()
    assert len(workspace.registry.list_assets()) == 20 and not orphan.exists()


# The list of recordings of a run

def test_list_of_recordings_that_cannot_be_read_names_its_file(service, tmp_path):
    snapshot = build_snapshot(service.registry, subject_id=cli.SUBJECT_ID)
    target = tmp_path / "run" / "snapshot.json"
    target.parent.mkdir()
    snapshot.save(target)
    assert DatasetSnapshot.load(target) == snapshot
    for damaged in (target.read_text(encoding="utf-8")[:200], "{}", "[]"):
        target.write_text(damaged, encoding="utf-8")
        with pytest.raises(ValueError, match="snapshot.json"):  # Not a position in the file, or a key.
            DatasetSnapshot.load(target)


# What the owner is told

def test_sentence_of_a_failed_or_discarded_take_is_offered_again(workspace, monkeypatch, capsys):
    failures = [RecordingError("input overflow")]

    class Glitchy:
        def __init__(self, **kwargs):
            pass

        def start(self, on_audio, on_error):
            on_audio(struct.pack("<h", 3000) * 96000)
            if failures:
                on_error(failures.pop())

        def stop(self):
            pass

    # A take that fails, one that is discarded, one that is kept; then the session is ended.
    answers(monkeypatch, "r", "", "r", "", "n", "r", "", "y", "q")
    cli.record(workspace, cli.build_parser().parse_args(["record"]), RecordingController(Glitchy))
    output = capsys.readouterr().out
    total = len(cli.PROMPT_BANK)
    assert output.count(f"[1/{total}]") == 3 and output.count(f"[2/{total}]") == 1
    (asset,) = workspace.registry.list_assets()
    assert f"[1/{total}] {asset.transcript}" in output  # The sentence that was kept is the first one.
    assert len(list((workspace.home / "recordings").glob("*.wav"))) == 1


def test_every_reason_for_leaving_a_recording_out_is_shown_in_words(workspace, capsys):
    def register(name, level, *, seconds=8, text="文章です。", approve=True):
        path = write_wav(workspace.home / "recordings" / f"{name}.wav", level, seconds)
        workspace.registry.register(path, asset_id=name, subject_id=cli.SUBJECT_ID, duration_seconds=seconds,
                                    sample_rate_hz=16000, consent_grant_id=workspace.grant_id(), transcript=text)
        if approve:
            workspace.registry.review(name, approve=True, reviewer="owner")
        return path

    register("revoked", 100)
    workspace.revoke_consent()
    grant_consent(workspace)
    register("pending", 101, approve=False)
    register("rejected", 102, approve=False)
    workspace.registry.review("rejected", approve=False, reviewer="owner")
    register("silent-text", 103, text=None)
    register("short", 104, seconds=0.5)
    register("long", 105, seconds=61)
    register("missing", 106).unlink()
    write_wav(register("changed", 107), 999)
    register("first", 108, text="同じ音声です。")
    register("second", 108, text="同じ音声です。")
    snapshot = select_recordings(workspace.registry, subject_id=cli.SUBJECT_ID)
    assert len(set(snapshot.excluded.values())) == 9  # One recording for each reason.
    summary = steps.excluded_summary(snapshot)
    assert not re.search(r"[a-z]+_[a-z_]+", summary), summary  # No internal reason name is left.
    labels = {"pending": "確認待ち", "rejected": "却下済み", "revoked": "同意を撤回済み", "silent-text": "台詞が未設定",
              "short": "1 秒未満", "long": "60 秒を超える", "missing": "ファイルが見つからない",
              "changed": "登録後に音声が変わった", "second": "同じ音声の重複"}
    assert all(label in summary for label in labels.values()) and summary.count(" 1 件") == 9
    assert "myvoice recordings" in steps.not_ready_message(snapshot)

    # The list of recordings says which recording is meant, and only for those left out.
    assert run(workspace, "recordings") == 0
    lines = {line.split("\t")[0]: line for line in capsys.readouterr().out.splitlines() if "\t" in line}
    for name, label in labels.items():
        assert f"学習の対象外: {label}" in lines[name]
    assert "学習の対象外" not in lines["first"]


def test_review_of_a_named_recording_shows_its_current_state(workspace, monkeypatch, capsys):
    asset_id = add_recording(workspace, 1)
    answers(monkeypatch, "s")
    capsys.readouterr()
    assert run(workspace, "review", asset_id) == 0
    assert "現在の状態: 承認済み" in capsys.readouterr().out
    answers(monkeypatch, "r")
    assert run(workspace, "review", asset_id) == 0
    answers(monkeypatch, "q")
    capsys.readouterr()
    assert run(workspace, "review", asset_id) == 0
    assert "現在の状態: 却下済み" in capsys.readouterr().out
    assert workspace.registry.get(asset_id).review_status is ReviewStatus.REJECTED


def test_no_command_takes_a_number_as_computing_device(capsys):
    parser = cli.build_parser()
    for command in (["start"], ["improve"], ["train"], ["compare", "some-model"],
                    ["speak", "こんにちは", "--output", "x.wav"]):
        with pytest.raises(SystemExit):
            parser.parse_args([*command, "--device", "2"])
        assert "--mic" in capsys.readouterr().err


def test_promoting_the_voice_in_use_changes_nothing(service):
    model = train(service)
    service.adopt_base(model.model_id)
    events = service.store.model_events(model.model_id)
    assert service.promote(model.model_id).status is ModelStatus.PROMOTED
    assert service.store.model_events(model.model_id) == events


# What a deletion reports

def test_deletion_reports_what_it_deleted_and_says_nothing_more_when_it_did_everything(workspace, monkeypatch, capsys):
    add_recording(workspace, 1)
    changed = add_recording(workspace, 2)
    workspace.revoke_consent()
    replies = iter(["y", "削除"])

    def answer(question=""):
        reply = next(replies)
        if reply == "削除":  # Meanwhile, in another window: a decision about one recording is taken back.
            workspace.registry.review(changed, approve=False, reviewer="owner", redo=True)
        return reply

    monkeypatch.setattr("builtins.input", answer)
    assert run(workspace, "delete-data") == 0
    output = capsys.readouterr().out
    assert "削除しました: 録音 2 件、登録情報のみ 0 件、学習 0 件" in output
    assert "もう一度 myvoice delete-data" not in output and workspace.registry.list_assets() == []


def test_deletion_counts_what_was_done_not_what_was_confirmed(workspace, monkeypatch, capsys):
    old = add_recording(workspace, 1)
    path = Path(workspace.registry.get(old).local_path)
    workspace.revoke_consent()
    replies = iter(["y", "削除"])

    def answer(question=""):
        reply = next(replies)
        if reply == "削除":  # Meanwhile, in another window: a new consent takes the file into use.
            grant_consent(workspace)
            assert run(workspace, "import", str(path.parent)) == 0
        return reply

    monkeypatch.setattr("builtins.input", answer)
    capsys.readouterr()
    assert run(workspace, "delete-data") == 0
    output = capsys.readouterr().out
    assert "削除しました: 録音 0 件、登録情報のみ 1 件、学習 0 件" in output and path.is_file()
    assert "もう一度 myvoice delete-data" in output  # Less than was confirmed: said so.


def test_voice_of_an_earlier_consent_is_explained_after_consenting_again(service, workspace, tmp_path, capsys):
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    earlier = train(service)
    service.adopt_base(earlier.model_id)
    workspace.revoke_consent()
    grant_consent(workspace)
    for command in (["promote", earlier.model_id],
                    ["speak", "こんにちは", "--model", earlier.model_id, "--output", str(tmp_path / "a.wav")]):
        assert run(workspace, *command) == 1
        assert "同意し直しても使えません" in capsys.readouterr().err  # "status" alone says: consent in force.


def test_comparison_with_a_voice_no_longer_in_use_is_refused_before_listening(service, workspace, monkeypatch,
                                                                              capsys):
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    service.adopt_base(train(service).model_id)
    first, second = train(service), train(service)
    for model in (first, second):
        service.compare(model.model_id)
        vote_all(service.store, model.model_id, Vote.TRAINED)
    assert run(workspace, "promote", first.model_id) == 0
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing may be asked"))
    for command in ("judge", "promote"):
        assert run(workspace, command, second.model_id) == 1
        assert f"myvoice compare {second.model_id}" in capsys.readouterr().err
    assert service.store.promoted(cli.SUBJECT_ID).model_id == first.model_id


def test_comparison_waits_for_the_moved_recordings_of_the_voice_in_use(service, workspace, tmp_path, monkeypatch,
                                                                         capsys):
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    base = train(service)
    service.adopt_base(base.model_id)
    for index in range(40, 60):
        add_recording(workspace, index)
    candidate = train(service)
    service.compare(candidate.model_id)
    vote_all(service.store, candidate.model_id, Vote.TRAINED)
    pairs = service.store.pairs(candidate.model_id)
    moved = tmp_path / "moved"
    moved.mkdir()
    for item in service.snapshot_of(base).training:
        shutil.move(item.path, moved)
    monkeypatch.setattr("builtins.input", lambda question="": pytest.fail("nothing may be asked"))
    for command in ("judge", "promote"):  # The voice in use did not change; it cannot be heard.
        assert run(workspace, command, candidate.model_id) == 1
        error = capsys.readouterr().err
        assert base.model_id in error and "myvoice import" in error and "変わっています" not in error
    assert service.store.pairs(candidate.model_id) == pairs  # The votes stay.
    assert run(workspace, "import", str(moved)) == 0
    assert run(workspace, "promote", candidate.model_id) == 0


def test_outdated_comparison_is_not_said_to_count_once_recordings_are_back(service, workspace, tmp_path,
                                                                               capsys):
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    service.adopt_base(train(service).model_id)
    older, newer = train(service), train(service)
    for model in (older, newer):
        service.compare(model.model_id)
        vote_all(service.store, model.model_id, Vote.TRAINED)
    assert run(workspace, "promote", newer.model_id) == 0
    for item in service.snapshot_of(newer).training:
        shutil.move(item.path, tmp_path)
    capsys.readouterr()
    assert run(workspace, "promote", older.model_id) == 1  # It was compared with the voice before that one.
    error = capsys.readouterr().err
    assert "変わっています" in error and "そのまま続けられます" not in error


def test_going_back_to_an_earlier_voice_needs_no_new_comparison(service, workspace, capsys):
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    service.adopt_base(train(service).model_id)
    second, third = train(service), train(service)
    for model in (second, third):
        service.compare(model.model_id)
        vote_all(service.store, model.model_id, Vote.TRAINED)
        assert run(workspace, "promote", model.model_id) == 0
        if model is second:
            continue
        # The comparison of the second voice was with the first one, which is not in use any more.
        assert run(workspace, "promote", second.model_id) == 0
    assert service.store.promoted(cli.SUBJECT_ID).model_id == second.model_id


def test_findings_of_an_import_name_the_recording_they_are_about(workspace, tmp_path, capsys):
    for name, level in (("a", 3200), ("b b", 3), ("c", 3300)):
        write_wav(tmp_path / "in" / f"{name}.wav", level)
        (tmp_path / "in" / f"{name}.txt").write_text(f"{name} の文章です。", encoding="utf-8")
    assert run(workspace, "import", str(tmp_path / "in")) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if "注意" in line]
    assert "音がほとんど入っていません" in lines[0] and all(line.startswith("b b: ") for line in lines)
    (tmp_path / "in" / "b b.txt").write_text("直した文章です。", encoding="utf-8")
    assert run(workspace, "import", str(tmp_path / "in")) == 0
    assert 'myvoice set-text "b b" ' in capsys.readouterr().out  # A name with a space works as shown.


def test_changed_transcript_of_a_known_recording_is_pointed_out_and_not_applied(workspace, tmp_path, capsys):
    path, text = write_wav(tmp_path / "in" / "voice.wav", 1100), tmp_path / "in" / "voice.txt"
    text.write_text("間違った 文章です。\n", encoding="utf-8")
    assert run(workspace, "import", str(path)) == 0
    capsys.readouterr()
    assert run(workspace, "import", str(path)) == 0  # The same text, apart from its line end.
    assert "違います" not in capsys.readouterr().out
    registered = workspace.registry.get("voice").transcript
    text.write_text("正しい文章です。\n", encoding="utf-8")
    for command in (["import", str(path)], ["import", str(path), "--text", "正しい文章です。"]):
        assert run(workspace, *command) == 0
        output = capsys.readouterr().out
        assert "登録済みの内容と違います" in output and 'myvoice set-text "voice"' in output
    assert workspace.registry.get("voice").transcript == registered


def test_every_finding_about_a_recording_has_words():
    source = Path(audio_quality.__file__).read_text(encoding="utf-8")
    findings = set(re.findall(r'warnings\.append\("(\w+)"\)', source))
    assert findings and findings == set(workspace_module._WARNING_LABELS)
