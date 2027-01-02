"""The local data directory and the pieces every command shares."""
from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path

from .audio_quality import AudioQualityReport, inspect_wav
from .consent import ConsentGrant, ConsentScope
from .dataset import DatasetAsset, DatasetRegistry, ReviewStatus
from .ledger import ConsentLedger
from .training.irodori import IrodoriEngine
from .training.service import TrainingService
from .training.snapshot import DatasetSnapshot, select_recordings
from .training.store import TrainingStore

SUBJECT_ID = "owner"  # This tool manages exactly one voice: its owner's.
POLICY_VERSION = "local-self-attested-v1"  # Approved on the keyboard.
SPOKEN_POLICY_VERSION = "local-self-attested-spoken-v1"  # Approved by reading a statement aloud.
REVIEWER = "owner"

# What the checks of a recording found, in words.
_WARNING_LABELS = {
    "recording_shorter_than_1_second": "1 秒未満の録音です",
    "recording_level_very_low": "音がほとんど入っていません。マイクのミュートと音量、"
                                "選んでいるマイク（myvoice devices で確認）を確かめてください",
    "possible_clipping": "音が大きすぎて割れている可能性があります。マイクから離れるか、マイクの音量を下げてください",
    "sample_rate_below_16khz": "サンプルレート（1 秒あたりの記録の細かさ）が 16 kHz 未満です",
    "more_than_half_recording_is_silence": "半分以上が無音です",
    "long_silence_detected": "2 秒以上続く無音があります",
}


class CommandError(Exception):
    """A problem the user can solve; shown without a traceback."""


class _MissingEngine:
    """Stands in until an engine is registered, so that everything else keeps working."""
    name = "none"

    def version(self) -> str:
        return "none"

    def problems(self) -> list[str]:
        return ["学習エンジンが未設定です。myvoice engine setup <フォルダー> を実行してください。"]


class Workspace:
    """All local data under one directory."""

    def __init__(self, home: Path):
        self.home = home.expanduser().resolve()
        self.ledger = ConsentLedger(self.home / "consent.sqlite3")
        self.registry = DatasetRegistry(self.home / "dataset.sqlite3", self.ledger)
        self.store = TrainingStore(self.home / "training.sqlite3")
        self._settings = self.home / "settings.json"
        self._adopt_earlier_settings()

    def settings(self) -> dict:
        return json.loads(self._settings.read_text(encoding="utf-8")) if self._settings.exists() else {}

    def update_settings(self, **values: str) -> None:
        self._write_settings(self.settings() | values)

    def _write_settings(self, settings: dict) -> None:
        self._settings.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

    def _adopt_earlier_settings(self) -> None:
        """Take over a data folder from a version that named the consent in its settings.

        That version withdrew only the consent named there. If that one is withdrawn,
        withdrawing was the owner's last word: any consent still in force goes with it.
        This happens before anything else reads a consent, and once: the name is dropped.
        """
        try:
            settings = self.settings()
        except (OSError, ValueError):
            return  # Reported where the settings are needed; a withdrawal must stay possible.
        if "grant_id" not in settings:
            return
        stored = settings.pop("grant_id")
        grants = self.ledger.grants(SUBJECT_ID)
        if any(grant.grant_id == stored and not grant.active for grant in grants):
            left = [grant for grant in grants if grant.active]
            for grant in left:
                self.ledger.revoke(grant.grant_id)
            if left:
                print("以前の版で同意を撤回した後も、別の同意が有効なまま残っていました。その同意も撤回しました。")
        with suppress(OSError):  # Tried again the next time; nothing is left to withdraw then.
            self._write_settings(settings)

    def consents(self) -> list[ConsentGrant]:
        """The owner's consents to training, oldest first, withdrawn ones included.

        The ledger is the only record of them, so that no consent can stay in force
        unnoticed.
        """
        return [grant for grant in self.ledger.grants(SUBJECT_ID)
                if ConsentScope.BASE_VOICE_TRAINING in grant.scopes]

    def grant_id(self) -> str:
        """The consent that new recordings are registered under."""
        grants = self.consents()
        active = [grant.grant_id for grant in grants if grant.active]
        if active:
            return active[-1]
        if grants:
            raise CommandError("同意は撤回済みです。もう一度始めるには myvoice start を実行してください。")
        raise CommandError("学習への同意がまだありません。先に myvoice start を実行してください。")

    def active_grant_id(self) -> str | None:
        try:
            return self.grant_id()
        except CommandError:
            return None

    def revoke_consent(self) -> None:
        """Withdraw every consent of the owner that is still in force."""
        for grant in self.ledger.grants(SUBJECT_ID):
            if grant.active:
                self.ledger.revoke(grant.grant_id)

    def pending_review(self) -> list[DatasetAsset]:
        """Recordings waiting for a decision. Those of a withdrawn consent are of no use any more."""
        active = {grant.grant_id for grant in self.consents() if grant.active}
        return [asset for asset in self.registry.list_assets(ReviewStatus.PENDING)
                if asset.consent_grant_id in active]

    def selection(self) -> DatasetSnapshot:
        """The recordings that training would use now."""
        return select_recordings(self.registry, subject_id=SUBJECT_ID)

    def engine(self) -> IrodoriEngine:
        settings = self.settings()
        if "engine_dir" not in settings:
            raise CommandError(_MissingEngine().problems()[0])
        return IrodoriEngine(settings["engine_dir"], settings.get("base_checkpoint"))

    def service(self) -> TrainingService:
        engine = self.engine() if "engine_dir" in self.settings() else _MissingEngine()
        return TrainingService(registry=self.registry, store=self.store, engine=engine,
                               runs_dir=self.home / "runs")


def ask(question: str, choices: str) -> str:
    while True:
        answer = input(question).strip().lower()
        if len(answer) == 1 and answer in choices:
            return answer
        print(f"{' / '.join(choices)} のどれかを入力してください。")


def print_warnings(report: AudioQualityReport, label: str = "  ") -> None:
    for warning in report.warnings:
        print(f"{label}注意: {_WARNING_LABELS.get(warning, warning)}")


def register_recording(workspace: Workspace, path: Path, asset_id: str,
                       transcript: str | None, *, label: str | None = None) -> DatasetAsset:
    """Register a WAV under the current consent.

    With a ``label`` to start each line with, what the checks found is shown, even if the
    registration then fails. Takes were already checked in front of the owner.
    """
    grant_id = workspace.grant_id()
    report = inspect_wav(path)
    if label is not None:
        print_warnings(report, label)
    return workspace.registry.register(
        path, asset_id=asset_id, subject_id=SUBJECT_ID, duration_seconds=report.duration_seconds,
        sample_rate_hz=report.sample_rate_hz, consent_grant_id=grant_id, transcript=transcript)
