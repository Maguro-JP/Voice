import ast
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

import myvoice.training.engine as engine_module
from myvoice import cli
from myvoice.capture import RecordingController
from myvoice.consent import ConsentError, ConsentScope, issue_grant
from myvoice.dataset import ReviewStatus
from myvoice.training import irodori
from myvoice.training.config import TrainingConfig
from myvoice.training.engine import EngineError, Measurement
from myvoice.training.irodori import IrodoriEngine, parse_progress
from myvoice.training.lock import TrainingInProgress, exclusive_lock
from myvoice.training.service import TrainingService
from myvoice.training.snapshot import DatasetNotReady, DatasetSnapshot, build_snapshot
from myvoice.training.store import ModelStatus, PromotionBlocked, RunStatus, Vote

FAKE_ENGINE = Path(__file__).parent / "fake_engine"


def write_wav(path, level, seconds=8):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
        wav.writeframes(struct.pack("<h", level) * int(16000 * seconds))
    return path


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """The real adapter, talking to stand-in scripts through real subprocesses."""
    directory = tmp_path / "engine"
    shutil.copytree(FAKE_ENGINE, directory)
    (directory / "configs").mkdir()
    (directory / "configs" / "train_v5_small_lora.yaml").touch()
    base = tmp_path / "base" / "model.safetensors"
    (base.parent / "tokenizer").mkdir(parents=True)
    base.write_bytes(b"base")
    monkeypatch.setattr(irodori, "BASE_SIZE_BYTES", 4)
    monkeypatch.setattr(IrodoriEngine, "python", Path(sys.executable))
    monkeypatch.setattr(IrodoriEngine, "version", lambda self: irodori.SUPPORTED_COMMIT)
    monkeypatch.delenv("FAKE_ENGINE", raising=False)
    # The measuring script needs machine learning libraries; stand in for its results.
    monkeypatch.setattr(IrodoriEngine, "measure", lambda self, clips, *, real, work_dir, guard=None: [
        Measurement(1.0, 0.0) if path in real else
        Measurement(0.5, 0.2) if "|None|" in path.read_text(encoding="utf-8") else Measurement(0.8, 0.1)
        for path, text in clips])
    return IrodoriEngine(directory, base)


@pytest.fixture
def workspace(tmp_path):
    space = cli.Workspace(tmp_path / "home")
    grant_consent(space)
    return space


def grant_consent(space):
    grant = space.ledger.issue(issue_grant(
        subject_id=cli.SUBJECT_ID, scopes={ConsentScope.BASE_VOICE_TRAINING}, identity_verified=True,
        explicitly_approved=True, policy_version="test"))
    return grant.grant_id


def add_recording(space, index, *, text=None, seconds=8, approve=True):
    asset_id = f"clip-{index:03d}"
    path = write_wav(space.home / "recordings" / f"{asset_id}.wav", 1000 + index, seconds)
    space.registry.register(path, asset_id=asset_id, subject_id=cli.SUBJECT_ID, duration_seconds=seconds,
                            sample_rate_hz=16000, consent_grant_id=space.grant_id(),
                            transcript=text if text is not None else f"文章その{index}です。")
    if approve:
        space.registry.review(asset_id, approve=True, reviewer="owner")
    return asset_id


@pytest.fixture
def service(workspace, engine):
    for index in range(20):
        add_recording(workspace, index)
    return TrainingService(registry=workspace.registry, store=workspace.store, engine=engine,
                           runs_dir=workspace.home / "runs")


def train(service, **options):
    return service.train(subject_id=cli.SUBJECT_ID, config=TrainingConfig(max_steps=20), **options)


def vote_all(store, model_id, vote):
    for pair in store.pairs(model_id):
        store.vote(pair.pair_id, vote)


# Dataset selection

def test_snapshot_keeps_retakes_of_a_sentence_on_one_side(workspace):
    for index in range(40):
        add_recording(workspace, index, text=f"文章その{index % 20}です。")
    snapshot = build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID)
    training, held_out = ({i.transcript for i in side} for side in (snapshot.training, snapshot.held_out))
    assert len(held_out) >= 2 and not training & held_out
    assert len(snapshot.training) + len(snapshot.held_out) == 40


def test_held_out_sentences_stay_held_out_when_dataset_grows(workspace):
    for index in range(60):
        add_recording(workspace, index, seconds=2)
    before = {i.transcript for i in build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID).held_out}
    for index in range(60, 90):
        add_recording(workspace, index, seconds=2)
    after = {i.transcript for i in build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID).held_out}
    assert before <= after


def test_snapshot_excludes_unusable_recordings_with_reasons(workspace):
    for index in range(20):
        add_recording(workspace, index)
    pending = add_recording(workspace, 50, approve=False)
    short = add_recording(workspace, 51, seconds=0.5)
    long = add_recording(workspace, 52, seconds=61)
    changed = add_recording(workspace, 53)
    write_wav(Path(workspace.registry.get(changed).local_path), 5)
    missing = add_recording(workspace, 54)
    Path(workspace.registry.get(missing).local_path).unlink()
    assert build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID).excluded == {
        pending: "review_pending", short: "shorter_than_1_second", long: "longer_than_60_seconds",
        changed: "audio_changed_after_registration", missing: "audio_missing"}


def test_training_refuses_small_dataset(workspace):
    add_recording(workspace, 0)
    with pytest.raises(DatasetNotReady):
        build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID)


def test_new_consent_does_not_revive_recordings_of_a_revoked_one(workspace):
    for index in range(20):
        add_recording(workspace, index)
    workspace.ledger.revoke(workspace.grant_id())
    with pytest.raises(DatasetNotReady, match="consent_not_active"):
        build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID)
    grant_consent(workspace)
    for index in range(100, 120):
        add_recording(workspace, index)
    snapshot = build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID)
    assert {i.asset_id for i in snapshot.training + snapshot.held_out} == \
        {f"clip-{i}" for i in range(100, 120)}


def test_correcting_a_transcript_requires_a_new_review(workspace):
    asset_id = add_recording(workspace, 1)
    assert workspace.registry.set_transcript(asset_id, "文章その1です。").review_status is ReviewStatus.APPROVED
    corrected = workspace.registry.set_transcript(asset_id, "直した文章です。")
    assert corrected.review_status is ReviewStatus.PENDING and corrected.reviewer is None
    assert len(workspace.registry.review_events(asset_id)) == 1


def test_database_from_before_transcripts_is_upgraded(tmp_path, workspace):
    add_recording(workspace, 1)
    import sqlite3
    db = sqlite3.connect(workspace.registry.database_path)
    db.execute("ALTER TABLE dataset_assets DROP COLUMN transcript"); db.commit(); db.close()
    asset = cli.Workspace(workspace.home).registry.get("clip-001")
    assert asset.transcript is None and asset.review_status is ReviewStatus.APPROVED


# Training

def test_training_registers_final_checkpoint_as_candidate(service):
    progress = []
    model = train(service, on_progress=progress.append)
    assert model.status is ModelStatus.CANDIDATE and model.validation_loss == 0.9
    assert Path(model.adapter_path).name == "checkpoint_final"
    assert [(p.step, p.loss, p.validation) for p in progress] == [(10, 1.5, False), (20, 0.9, True)]
    assert [r.status for r in service.store.runs()] == [RunStatus.SUCCEEDED]
    manifest = (service.runs_dir / model.run_id / "manifest.jsonl").read_text(encoding="utf-8")
    assert all(i.transcript not in manifest for i in service.snapshot_of(model).held_out)


@pytest.mark.parametrize("mode, message", [("oom", "batch-size"), ("empty", "usable checkpoint")])
def test_failed_training_leaves_no_model(service, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_ENGINE", mode)
    with pytest.raises(EngineError, match=message):
        train(service)
    assert service.store.models() == []
    assert service.store.runs()[0].status is RunStatus.FAILED


def test_training_stops_when_engine_drops_a_recording(service, workspace):
    text = next(i.transcript for i in build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID).training)
    asset = next(a for a in workspace.registry.list_assets() if a.transcript == text)
    # A sentence hashed to the training side that the stand-in engine refuses to encode.
    for suffix in range(50):
        workspace.registry.set_transcript(asset.asset_id, f"SKIP{suffix}")
        workspace.registry.review(asset.asset_id, approve=True, reviewer="owner")
        if any("SKIP" in i.transcript for i in
               build_snapshot(workspace.registry, subject_id=cli.SUBJECT_ID).training):
            break
    with pytest.raises(EngineError, match="encoded"):
        train(service)


def test_crashed_training_resumes_from_last_complete_checkpoint(service, monkeypatch):
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    with pytest.raises(EngineError):
        train(service)
    (run,) = service.store.runs()
    monkeypatch.delenv("FAKE_ENGINE")
    model = service.resume(run.run_id)
    log = (service.runs_dir / run.run_id / "train.log").read_text(encoding="utf-8")
    assert "RESUMED checkpoint_0000006" in log
    assert model.run_id == run.run_id and service.store.run(run.run_id).status is RunStatus.SUCCEEDED
    with pytest.raises(ValueError, match="already complete"):
        service.resume(run.run_id)


def test_resume_without_checkpoint_starts_the_run_over(service, monkeypatch):
    monkeypatch.setenv("FAKE_ENGINE", "oom")
    with pytest.raises(EngineError):
        train(service)
    monkeypatch.delenv("FAKE_ENGINE")
    model = service.resume(service.store.runs()[0].run_id)
    assert "RESUMED" not in (service.runs_dir / model.run_id / "train.log").read_text(encoding="utf-8")


def test_resume_refuses_changed_recordings_and_revoked_consent(service, workspace, monkeypatch):
    monkeypatch.setenv("FAKE_ENGINE", "crash")
    with pytest.raises(EngineError):
        train(service)
    run_id = service.store.runs()[0].run_id
    monkeypatch.delenv("FAKE_ENGINE")
    item = DatasetSnapshot.load(service.runs_dir / run_id / "snapshot.json").training[0]
    workspace.registry.set_transcript(item.asset_id, "直した文章です。")
    workspace.registry.review(item.asset_id, approve=True, reviewer="owner")
    with pytest.raises(ValueError, match="changed after"):
        service.resume(run_id)
    workspace.ledger.revoke(workspace.grant_id())
    with pytest.raises(ConsentError):
        service.resume(run_id)
    assert service.store.run(run_id).status is RunStatus.FAILED


def _process_gone(pid):
    if sys.platform == "win32":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_revoking_consent_stops_running_training(service, workspace, monkeypatch, tmp_path):
    pid_file = tmp_path / "pid"
    monkeypatch.setenv("FAKE_ENGINE", "hang")
    monkeypatch.setenv("FAKE_PID_FILE", str(pid_file))
    monkeypatch.setattr(engine_module, "GUARD_INTERVAL_SECONDS", 0.1)

    def revoke_once_running():
        while not (pid_file.exists() and pid_file.read_text()):
            time.sleep(0.05)
        workspace.ledger.revoke(workspace.grant_id())

    thread = threading.Thread(target=revoke_once_running)
    thread.start()
    started = time.monotonic()
    with pytest.raises(ConsentError):
        train(service)
    thread.join()
    assert time.monotonic() - started < 60
    assert _process_gone(int(pid_file.read_text()))
    assert service.store.runs()[0].status is RunStatus.CANCELLED
    assert service.store.models() == []


def test_only_one_training_at_a_time_and_crashed_runs_are_closed(service):
    service.store.start_run(run_id="crashed", subject_id="owner", engine="e", engine_version="v", config={})
    with exclusive_lock(service.runs_dir / "training.lock"):
        with pytest.raises(TrainingInProgress):
            train(service)
    train(service)
    assert [r.status for r in service.store.runs()] == [RunStatus.INTERRUPTED, RunStatus.SUCCEEDED]


def test_engine_problems_are_reported_before_anything_runs(service):
    service.engine.base_checkpoint = None
    with pytest.raises(EngineError, match="engine fetch"):
        train(service)
    assert service.store.runs() == []


# Evaluation, promotion and use

def test_promotion_requires_a_won_comparison_and_supports_rollback(service):
    store, first = service.store, train(service)
    with pytest.raises(PromotionBlocked):
        service.promote(first.model_id)
    service.compare(first.model_id)
    pairs = store.pairs(first.model_id)
    assert len(pairs) >= 2 and {p.baseline for p in pairs} == {"untrained"}
    for pair in pairs:
        assert first.adapter_path in Path(pair.trained_path).read_text(encoding="utf-8")
        assert "|None|" in Path(pair.baseline_path).read_text(encoding="utf-8")
    vote_all(store, first.model_id, Vote.SAME)
    with pytest.raises(PromotionBlocked, match="not preferred"):
        service.promote(first.model_id)
    vote_all(store, first.model_id, Vote.TRAINED)
    service.promote(first.model_id)

    second = train(service)
    service.compare(second.model_id)
    assert {p.baseline for p in store.pairs(second.model_id)} == {first.model_id}
    vote_all(store, second.model_id, Vote.TRAINED)
    service.promote(second.model_id)
    assert store.model(first.model_id).status is ModelStatus.RETIRED
    service.promote(first.model_id)
    assert store.promoted(cli.SUBJECT_ID).model_id == first.model_id
    assert store.model(second.model_id).status is ModelStatus.RETIRED


def test_revoked_consent_blocks_speaking_comparing_and_promoting(service, workspace, tmp_path):
    model = train(service)
    service.speak(model, "-こんにちは", tmp_path / "ok.wav")
    assert (tmp_path / "ok.wav").read_text(encoding="utf-8").startswith("-こんにちは|")
    workspace.ledger.revoke(workspace.grant_id())
    for action in (lambda: service.speak(model, "こんにちは", tmp_path / "no.wav"),
                   lambda: service.compare(model.model_id), lambda: service.promote(model.model_id)):
        with pytest.raises(ConsentError):
            action()
    assert not (tmp_path / "no.wav").exists()


def test_speech_without_watermark_is_discarded(service, monkeypatch, tmp_path):
    model = train(service)
    monkeypatch.setenv("FAKE_ENGINE", "unmarked")
    with pytest.raises(EngineError, match="watermark"):
        service.speak(model, "こんにちは", tmp_path / "speech.wav")
    assert not (tmp_path / "speech.wav").exists()


def test_speaking_never_overwrites_a_file(service, tmp_path):
    model, output = train(service), tmp_path / "speech.wav"
    output.write_text("mine")
    with pytest.raises(FileExistsError):
        service.speak(model, "こんにちは", output)
    assert output.read_text() == "mine"


def test_progress_lines():
    assert parse_progress("valid final step=30 loss=0.5 rf=0.4 (samples=1)").validation
    assert parse_progress("Compute precision=bf16") is None


# Command line

def answers(monkeypatch, *replies):
    queue = iter(replies)
    monkeypatch.setattr("builtins.input", lambda question="": next(queue))


def test_cli_from_consent_to_speech(tmp_path, engine, monkeypatch, capsys):
    home = ["--home", str(tmp_path / "home")]
    run = lambda *argv: cli.main([*home, *argv])
    source = tmp_path / "source"
    for index in range(20):
        write_wav(source / f"voice{index:02d}.wav", 1000 + index)
        (source / f"voice{index:02d}.txt").write_text(f"文章その{index}です。\n", encoding="utf-8")
    assert run("import", str(source)) == 1  # No consent yet.
    answers(monkeypatch, "y", "y")
    assert run("consent", "grant") == 0
    assert run("import", str(source)) == 0
    answers(monkeypatch, "e", "直した文章です。", "a", *"a" * 19)
    assert run("review") == 0
    cli.Workspace(tmp_path / "home").update_settings(engine_dir=str(engine.engine_dir),
                                                     base_checkpoint=str(engine.base_checkpoint))
    assert run("train", "--steps", "20") == 0
    space = cli.Workspace(tmp_path / "home")
    model_id = space.store.models()[0].model_id
    assert run("speak", "こんにちは", "--output", str(tmp_path / "a.wav")) == 1  # Nothing promoted.
    assert run("compare", model_id) == 0
    answers(monkeypatch, *("a" if p.trained_is_a else "b" for p in space.store.pairs(model_id)))
    capsys.readouterr()
    assert run("judge", model_id) == 0
    assert "学習後: 類似度 0.800 / 読み誤り率 10.0%" in capsys.readouterr().out
    assert run("promote", model_id) == 0
    assert run("speak", "こんにちは", "--output", str(tmp_path / "a.wav")) == 0
    assert run("models") == 0 and run("recordings") == 0
    assert "Traceback" not in capsys.readouterr().err


def test_same_file_can_be_imported_again_under_a_new_consent(workspace, tmp_path, capsys):
    source = write_wav(tmp_path / "voice.wav", 1000)
    run = lambda: cli.main(["--home", str(workspace.home), "import", str(source), "--text", "こんにちは。"])
    run(); run()
    assert len(workspace.registry.list_assets()) == 1
    workspace.ledger.revoke(workspace.grant_id())
    grant_id = grant_consent(workspace)
    run(); run()
    assets = workspace.registry.list_assets()
    assert len(assets) == 2 and assets[1].consent_grant_id == grant_id


def test_closed_input_ends_without_traceback(workspace, monkeypatch):
    def closed(question=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", closed)
    assert cli.main(["--home", str(workspace.home), "consent", "revoke"]) == 130
    workspace.grant_id()  # Still active.


def test_failed_measurement_keeps_the_listening_comparison(service, workspace, monkeypatch, capsys):
    model = train(service)
    def fail(self, *args, **kwargs):
        raise EngineError("no model")
    monkeypatch.setattr(IrodoriEngine, "measure", fail)
    workspace.update_settings(engine_dir=str(service.engine.engine_dir),
                              base_checkpoint=str(service.engine.base_checkpoint))
    assert cli.main(["--home", str(workspace.home), "compare", model.model_id]) == 0
    assert "測定できませんでした" in capsys.readouterr().out
    assert service.store.pairs(model.model_id) and not service.store.measurements(model.model_id)


def test_interrupted_confirmation_discards_the_take(workspace, monkeypatch):
    class Microphone:
        def __init__(self, **kwargs): pass
        def start(self, on_audio, on_error): on_audio(struct.pack("<h", 3000) * 96000)
        def stop(self): pass

    answers(monkeypatch, "r", "")  # Input ends at the confirmation.
    with pytest.raises(StopIteration):
        cli.record(workspace, cli.build_parser().parse_args(["record"]), RecordingController(Microphone))
    assert list((workspace.home / "recordings").glob("*.wav")) == []


def test_delete_data_offers_recordings_left_by_a_crash(workspace, monkeypatch, capsys):
    kept = add_recording(workspace, 1)
    orphan = write_wav(workspace.home / "recordings" / "orphan.wav", 500)
    answers(monkeypatch, "y", "削除")
    assert cli.main(["--home", str(workspace.home), "delete-data"]) == 0
    assert str(orphan) in capsys.readouterr().out and not orphan.exists()
    assert Path(workspace.registry.get(kept).local_path).exists()


def test_cli_guided_recording_saves_approved_clip_with_transcript(workspace, monkeypatch):
    class Microphone:
        def __init__(self, **kwargs): pass
        def start(self, on_audio, on_error): on_audio(struct.pack("<h", 3000) * 96000)
        def stop(self): pass

    args = cli.build_parser().parse_args(["record"])
    answers(monkeypatch, "r", "", "n", "r", "", "y", "s", "q")
    cli.record(workspace, args, RecordingController(Microphone))
    (asset,) = workspace.registry.list_assets()
    assert asset.review_status is ReviewStatus.APPROVED
    assert asset.transcript in {p.text for p in cli.PROMPT_BANK}
    assert len(list((workspace.home / "recordings").glob("*.wav"))) == 1


# Deletion

def test_delete_data_removes_only_revoked_data(service, workspace, tmp_path, monkeypatch, capsys):
    run = lambda: cli.main(["--home", str(workspace.home), "delete-data"])
    original = write_wav(tmp_path / "mine.wav", 900)
    cli.main(["--home", str(workspace.home), "import", str(original), "--text", "秘密の文章です。"])
    old = train(service)
    service.compare(old.model_id)
    assert run() == 0 and len(workspace.registry.list_assets()) == 21  # Consent is active.

    workspace.ledger.revoke(workspace.grant_id())
    grant_consent(workspace)
    for index in range(100, 120):
        add_recording(workspace, index)
    new = train(service)
    answers(monkeypatch, "y", "いいえ")
    assert run() == 0 and len(workspace.registry.list_assets()) == 41  # Not confirmed.

    answers(monkeypatch, "y", "削除")
    assert run() == 0
    assert {a.asset_id for a in workspace.registry.list_assets()} == {f"clip-{i}" for i in range(100, 120)}
    assert original.exists() and len(list((workspace.home / "recordings").iterdir())) == 20
    assert not (service.runs_dir / old.run_id).exists() and Path(new.adapter_path).exists()
    assert service.store.model(old.model_id).status is ModelStatus.DELETED
    assert service.store.pairs(old.model_id) == []
    for database in workspace.home.glob("*.sqlite3"):
        assert "秘密の文章".encode() not in database.read_bytes()
    with pytest.raises(FileNotFoundError):
        service.speak(service.store.model(old.model_id), "こんにちは", tmp_path / "x.wav")
    with pytest.raises(ValueError, match="no longer exists"):
        service.store.finish_run(old.run_id, RunStatus.FAILED)
        service.resume(old.run_id)
    capsys.readouterr()
    assert run() == 0 and "対象はありません" in capsys.readouterr().out


def test_failed_preparation_names_the_path_limit_of_windows_only_when_it_applies(tmp_path):
    short, long = Path("C:/d/runs/_c"), Path("C:/" + "d" * 70 + "/runs/_c")
    assert irodori.long_path_hint(short, windows=True) == ""
    assert irodori.long_path_hint(long, windows=False) == ""
    assert f"at least {len(str(long)) - 77} characters shorter" in irodori.long_path_hint(long, windows=True)


# Needs the installed engine environment (its Python with torch); skipped without it

def _engine_python() -> Path | None:
    if "IRODORI_TTS_DIR" not in os.environ:
        return None
    python = IrodoriEngine(os.environ["IRODORI_TTS_DIR"]).python
    return python if python.exists() else None


_CUTS = """
import sys
import torch
sys.path.insert(0, sys.argv[1])
from measure_speech import RATE, pieces

torch.manual_seed(0)
assert [len(part) for part in pieces(torch.randn(30 * RATE))] == [30 * RATE]
for seconds in (30.1, 30.3, 31.0, 49.9, 50.1, 60.0, 75.2, 100.0):
    wave = torch.randn(int(seconds * RATE))
    count = -(-len(wave) // (25 * RATE))
    quiet = [len(wave) * k // count + RATE for k in range(1, count)]  # A pause 1 s after each even cut.
    for middle in quiet:
        wave[middle - RATE // 5:middle + RATE // 5] *= 0.001
    parts = pieces(wave)
    assert torch.equal(torch.cat(list(parts)), wave), seconds
    assert len(parts) == count and all(10 * RATE <= len(part) <= 30 * RATE for part in parts), seconds
    ends = torch.tensor([len(part) for part in parts]).cumsum(0)[:-1].tolist()
    assert all(abs(end - middle) < RATE // 5 for end, middle in zip(ends, quiet)), (seconds, ends, quiet)
print("ok")
"""


@pytest.mark.skipif(_engine_python() is None, reason="needs the installed engine environment")
def test_real_engine_environment_cuts_long_clips_at_pauses():
    script = Path(irodori.__file__).parent.parent / "data"
    result = subprocess.run([str(_engine_python()), "-c", _CUTS, str(script)], capture_output=True, text=True,
                            timeout=600)
    assert result.stdout.strip() == "ok", result.stderr[-2000:]


# Compatibility with the real engine source; needs its checkout but none of its dependencies

@pytest.mark.skipif("IRODORI_TTS_DIR" not in os.environ, reason="set IRODORI_TTS_DIR to an engine checkout")
def test_every_option_exists_in_the_real_engine(tmp_path, monkeypatch):
    root = Path(os.environ["IRODORI_TTS_DIR"])
    calls = []

    def capture(argv, **kwargs):
        calls.append(argv)
        if argv[1] == "prepare_manifest.py":
            Path(argv[argv.index("--output-manifest") + 1]).write_text("", encoding="utf-8")
        elif argv[1] == "infer.py":
            Path(argv[argv.index("--output-wav") + 1]).touch()

    monkeypatch.setattr(irodori, "run_supervised", capture)
    monkeypatch.setattr(IrodoriEngine, "_final_checkpoint", staticmethod(lambda directory: None))
    adapter = IrodoriEngine(root, tmp_path / "model.safetensors")
    assert adapter.version() == irodori.SUPPORTED_COMMIT
    config = TrainingConfig(device="cuda")
    adapter.prepare([], tmp_path, config, lambda: None)
    adapter.train(tmp_path, config, lambda: None, lambda progress: None)
    monkeypatch.setattr(IrodoriEngine, "_latest_checkpoint", staticmethod(lambda directory: tmp_path))
    adapter.train(tmp_path, config, lambda: None, lambda progress: None, resume=True)
    adapter.synthesize("x", references=[tmp_path], adapter=tmp_path, output=tmp_path / "o.wav",
                       seed=0, device="cuda")
    sources = {"prepare_manifest.py": "prepare_manifest.py", "infer.py": "infer.py",
               "train.py": "irodori_tts/training/cli.py"}
    for argv in calls:
        known = set()
        for node in ast.walk(ast.parse((root / sources[argv[1]]).read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            strings = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in ("_add", "_add_flag"):
                strings = ["--" + s.replace("_", "-") for s in strings]
            if name in ("add_argument", "_add", "_add_flag"):
                known.update(s for s in strings if s.startswith("--"))
        used = {a.split("=")[0] for a in argv[2:] if a.startswith("--")}
        unknown = {o for o in used if o not in known and o.replace("--no-", "--", 1) not in known}
        assert not unknown, f"{argv[1]} does not accept {unknown}"
