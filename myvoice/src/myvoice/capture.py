"""Explicit local microphone recording with a lazy sounddevice adapter."""
from __future__ import annotations
from contextlib import suppress
from dataclasses import dataclass
from array import array
import math
from enum import StrEnum
from pathlib import Path
from threading import Lock, Thread
from typing import Callable, Protocol
import queue
import wave

@dataclass(frozen=True, slots=True)
class InputDevice:
    index: int
    name: str
    max_input_channels: int
    default_sample_rate: int

@dataclass(frozen=True, slots=True)
class AudioLevel:
    peak_normalized: float
    rms_normalized: float
    clipping_ratio: float
    frames_received: int


@dataclass(frozen=True, slots=True)
class RecordingResult:
    path: Path
    sample_rate_hz: int
    channels: int
    sample_width_bytes: int
    frames: int
    duration_seconds: float

class RecordingState(StrEnum):
    IDLE = "idle"
    RECORDING = "recording"
    STOPPING = "stopping"

class AudioInput(Protocol):
    def start(self, on_audio: Callable[[bytes], None], on_error: Callable[[BaseException], None]) -> None: ...
    def stop(self) -> None: ...

class RecordingError(RuntimeError):
    pass

class RecordingController:
    """Owns one user-initiated recording session and writes local PCM16 WAV."""

    def __init__(self, input_factory: Callable[..., AudioInput]):
        self._input_factory = input_factory
        self._lock = Lock()
        self._state = RecordingState.IDLE
        self._stream = None
        self._writer = None
        self._queue = None
        self._error = None
        self._path = None
        self._sample_rate = 0
        self._channels = 0
        self._frames = 0
        self._level = AudioLevel(0.0, 0.0, 0.0, 0)

    @property
    def state(self) -> RecordingState:
        with self._lock:
            return self._state

    @property
    def level(self) -> AudioLevel:
        with self._lock:
            return self._level

    def start(self, path: str | Path, *, sample_rate_hz: int = 24000,
              channels: int = 1, device: int | None = None) -> None:
        output = Path(path).expanduser().resolve()
        if output.suffix.lower() != ".wav":
            raise ValueError("recording output must use .wav")
        if sample_rate_hz < 16000:
            raise ValueError("sample_rate_hz must be at least 16000")
        if channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        with self._lock:
            if self._state is not RecordingState.IDLE:
                raise RecordingError("a recording session is already active")
            if output.exists():
                raise FileExistsError(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            self._path, self._sample_rate, self._channels = output, sample_rate_hz, channels
            self._frames, self._error = 0, None
            self._level = AudioLevel(0.0, 0.0, 0.0, 0)
            self._queue = queue.Queue(maxsize=256)
            self._state = RecordingState.RECORDING
        try:
            self._stream = self._input_factory(sample_rate_hz=sample_rate_hz, channels=channels, device=device)
            self._writer = Thread(target=self._write_wav, name="myvoice-wav-writer", daemon=True)
            self._writer.start()
            self._stream.start(self._on_audio, self._on_error)
        except BaseException as exc:
            if self._stream is not None:
                with suppress(Exception):
                    self._stream.stop()  # Release the device that was opened.
            self._finish_writer()
            with self._lock:
                self._state, self._stream, self._writer = RecordingState.IDLE, None, None
            with suppress(OSError):
                output.unlink(missing_ok=True)  # Made by this call: it did not exist before.
            if isinstance(exc, Exception) and not isinstance(exc, RecordingError):
                # Audio libraries have error types of their own, for instance for a device
                # number that does not exist.
                raise RecordingError(str(exc) or type(exc).__name__) from exc
            raise

    def _on_audio(self, pcm16: bytes) -> None:
        if not pcm16 or self._queue is None:
            return
        if len(pcm16) % (2 * self._channels):
            self._on_error(RecordingError("backend returned incomplete PCM frame"))
            return
        samples = array("h")
        samples.frombytes(pcm16)
        if samples:
            peak = max(abs(value) for value in samples) / 32768.0
            rms = math.sqrt(sum(value * value for value in samples) / len(samples)) / 32768.0
            clipping = sum(abs(value) >= 32767 for value in samples) / len(samples)
            with self._lock:
                self._level = AudioLevel(peak, rms, clipping, self._level.frames_received + len(samples) // self._channels)
        try:
            self._queue.put_nowait(pcm16)
        except queue.Full:
            self._on_error(RecordingError("audio writer fell behind; recording stopped"))

    def _on_error(self, error: BaseException) -> None:
        with self._lock:
            if self._error is None:
                self._error = error

    def _write_wav(self) -> None:
        try:
            with wave.open(str(self._path), "wb") as wav:
                wav.setnchannels(self._channels)
                wav.setsampwidth(2)
                wav.setframerate(self._sample_rate)
                while True:
                    chunk = self._queue.get()
                    if chunk is None:
                        break
                    frame_bytes = 2 * self._channels
                    if len(chunk) % frame_bytes:
                        raise RecordingError("backend returned incomplete PCM frame")
                    wav.writeframesraw(chunk)
                    self._frames += len(chunk) // frame_bytes
        except BaseException as exc:
            self._on_error(exc)

    def _finish_writer(self) -> None:
        if self._queue is None or self._writer is None:
            return
        # Do not block forever trying to enqueue the sentinel if the writer
        # has already failed and the bounded queue is full.
        while self._writer.is_alive():
            try:
                self._queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self._writer.join(timeout=10)
        if self._writer.is_alive():
            self._on_error(RecordingError("audio writer did not stop within 10 seconds"))

    def cancel(self) -> None:
        """Stop the active session and discard its partial WAV file."""
        with self._lock:
            if self._state is not RecordingState.RECORDING:
                raise RecordingError("no active recording session")
            self._state = RecordingState.STOPPING
            stream, path = self._stream, self._path
        stop_error = None
        try:
            if stream is not None:
                stream.stop()
        except BaseException as exc:
            stop_error = exc
        finally:
            self._finish_writer()
            writer_alive = self._writer is not None and self._writer.is_alive()
            with self._lock:
                self._state, self._stream, self._writer, self._queue = RecordingState.IDLE, None, None, None
        if writer_alive:
            raise RecordingError("cannot safely discard recording while audio writer is still active")
        if path is not None:
            path.unlink(missing_ok=True)
        if stop_error is not None:
            raise RecordingError(f"recording cancellation encountered an input error: {stop_error}") from stop_error

    def stop(self) -> RecordingResult:
        with self._lock:
            if self._state is not RecordingState.RECORDING:
                raise RecordingError("no active recording session")
            self._state = RecordingState.STOPPING
            stream = self._stream
        stop_error = None
        try:
            if stream is not None:
                stream.stop()
        except BaseException as exc:
            stop_error = exc
        finally:
            self._finish_writer()
            with self._lock:
                path, rate, channels, frames = self._path, self._sample_rate, self._channels, self._frames
                error = self._error or stop_error
                self._state, self._stream, self._writer, self._queue = RecordingState.IDLE, None, None, None
        if error is not None:
            raise RecordingError(f"recording failed: {error}") from error
        if frames == 0:
            path.unlink(missing_ok=True)
            raise RecordingError("no audio frames were captured")
        return RecordingResult(path, rate, channels, 2, frames, frames / rate)

def _audio_library():
    """The optional audio dependency, or a RecordingError that says what is missing."""
    try:
        import sounddevice
    except ImportError as exc:
        raise RecordingError("install myvoice[audio] for microphone support") from exc
    except OSError as exc:  # The package is installed, but the PortAudio library it loads is not.
        raise RecordingError(f"the audio library could not be loaded: {exc}") from exc
    return sounddevice


def list_input_devices() -> list[InputDevice]:
    """Enumerate input devices. Requires the optional audio dependency."""
    sd = _audio_library()
    try:
        found = list(sd.query_devices())
    except sd.PortAudioError as exc:
        raise RecordingError(str(exc)) from exc
    return [InputDevice(i, str(d["name"]), int(d["max_input_channels"]), int(d["default_samplerate"]))
            for i, d in enumerate(found) if int(d.get("max_input_channels", 0)) > 0]

class SoundDeviceInput:
    """PortAudio adapter. Callback forwards raw PCM16 blocks to the writer queue."""
    def __init__(self, *, sample_rate_hz: int, channels: int, device: int | None = None):
        sd = _audio_library()
        self._stream = sd.RawInputStream(samplerate=sample_rate_hz, channels=channels,
                                         dtype="int16", device=device, callback=self._callback)
        self._on_audio = None
        self._on_error = None

    def _callback(self, indata, frames, time_info, status):
        if status and self._on_error:
            self._on_error(RecordingError(str(status)))
        if self._on_audio:
            self._on_audio(bytes(indata))

    def start(self, on_audio, on_error):
        self._on_audio, self._on_error = on_audio, on_error
        self._stream.start()

    def stop(self):
        try:
            self._stream.stop()
        finally:
            self._stream.close()

def create_windows_recorder() -> RecordingController:
    return RecordingController(lambda **kwargs: SoundDeviceInput(**kwargs))
