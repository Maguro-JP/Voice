"""Dependency-free PCM WAV preflight inspection, including silence analysis."""
import math
import wave
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AudioQualityReport:
    path: str
    duration_seconds: float
    sample_rate_hz: int
    channels: int
    sample_width_bytes: int
    peak_normalized: float
    rms_normalized: float
    clipping_ratio: float
    silence_ratio: float
    longest_silence_seconds: float
    level_windows: tuple[float, ...]
    warnings: tuple[str, ...]

    def to_dict(self):
        return asdict(self)


def _decode_pcm(data: bytes, width: int) -> list[int]:
    if width == 1:
        return [b - 128 for b in data]
    if width not in (2, 3, 4):
        raise ValueError(f"unsupported PCM sample width: {width}")
    result = []
    for i in range(0, len(data) - width + 1, width):
        value = int.from_bytes(data[i:i + width], "little", signed=(width != 3))
        if width == 3 and value & 0x800000:
            value -= 1 << 24
        result.append(value)
    return result


def inspect_wav(path: str | Path, *, silence_threshold_dbfs: float = -45.0,
                window_ms: int = 20) -> AudioQualityReport:
    """Inspect PCM WAV; silence is a heuristic, not speech/VAD detection."""
    if not math.isfinite(silence_threshold_dbfs) or not -120 <= silence_threshold_dbfs < 0:
        raise ValueError("silence_threshold_dbfs must be finite and between -120 and 0")
    if window_ms < 5 or window_ms > 1000:
        raise ValueError("window_ms must be between 5 and 1000")
    file_path = Path(path)
    try:
        with wave.open(str(file_path), "rb") as wav:
            channels, rate, width = wav.getnchannels(), wav.getframerate(), wav.getsampwidth()
            frame_count = wav.getnframes()
            frames = wav.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        # Compressed, floating-point and empty files end here.
        raise ValueError(f"not an uncompressed PCM WAV file ({exc or 'no data'})") from exc
    if rate <= 0 or channels <= 0:
        raise ValueError("invalid WAV metadata")
    frame_bytes = channels * width
    if len(frames) != frame_count * frame_bytes:
        raise ValueError("WAV holds less audio than its header announces")
    samples = _decode_pcm(frames, width)
    if not samples:
        raise ValueError("WAV contains no audio samples")
    scale = float(1 << (width * 8 - 1))
    peak = max(abs(x) for x in samples) / scale
    rms = math.sqrt(sum(x * x for x in samples) / len(samples)) / scale
    clipping = sum(abs(x) >= scale - 1 for x in samples) / len(samples)
    duration = frame_count / rate

    frames_per_window = max(1, round(rate * window_ms / 1000))
    threshold = 10 ** (silence_threshold_dbfs / 20)
    levels = []
    silent_frames = 0
    longest_silence_frames = current_silence_frames = 0
    for start in range(0, frame_count, frames_per_window):
        end = min(frame_count, start + frames_per_window)
        chunk = samples[start * channels:end * channels]
        level = math.sqrt(sum(x * x for x in chunk) / len(chunk)) / scale
        levels.append(round(level, 6))
        chunk_frames = end - start
        if level < threshold:
            silent_frames += chunk_frames
            current_silence_frames += chunk_frames
            longest_silence_frames = max(longest_silence_frames, current_silence_frames)
        else:
            current_silence_frames = 0

    silence_ratio = silent_frames / frame_count
    longest_silence = longest_silence_frames / rate
    warnings = []
    if duration < 1:
        warnings.append("recording_shorter_than_1_second")
    if peak < 0.05:
        warnings.append("recording_level_very_low")
    if clipping > 0.001:
        warnings.append("possible_clipping")
    if rate < 16000:
        warnings.append("sample_rate_below_16khz")
    if silence_ratio > 0.5:
        warnings.append("more_than_half_recording_is_silence")
    if longest_silence >= 2:
        warnings.append("long_silence_detected")
    return AudioQualityReport(
        str(file_path), duration, rate, channels, width, round(peak, 6),
        round(rms, 6), round(clipping, 6), round(silence_ratio, 6),
        round(longest_silence, 3), tuple(levels), tuple(warnings)
    )
