"""Dependency-free PCM WAV preflight inspection."""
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
        value = int.from_bytes(data[i:i+width], "little", signed=(width != 3))
        if width == 3 and value & 0x800000:
            value -= 1 << 24
        result.append(value)
    return result

def inspect_wav(path: str | Path) -> AudioQualityReport:
    file_path = Path(path)
    with wave.open(str(file_path), "rb") as wav:
        channels, rate, width = wav.getnchannels(), wav.getframerate(), wav.getsampwidth()
        frame_count = wav.getnframes()
        frames = wav.readframes(frame_count)
    if rate <= 0 or channels <= 0:
        raise ValueError("invalid WAV metadata")
    samples = _decode_pcm(frames, width)
    if not samples:
        raise ValueError("WAV contains no audio samples")
    scale = float(1 << (width * 8 - 1))
    peak = max(abs(x) for x in samples) / scale
    rms = math.sqrt(sum(x*x for x in samples) / len(samples)) / scale
    clipping = sum(abs(x) >= scale - 1 for x in samples) / len(samples)
    duration = frame_count / rate
    warnings = []
    if duration < 1:
        warnings.append("recording_shorter_than_1_second")
    if peak < 0.05:
        warnings.append("recording_level_very_low")
    if clipping > 0.001:
        warnings.append("possible_clipping")
    if rate < 16000:
        warnings.append("sample_rate_below_16khz")
    return AudioQualityReport(str(file_path), duration, rate, channels, width,
                              round(peak, 6), round(rms, 6), round(clipping, 6),
                              tuple(warnings))
