"""Dependency-light WAV validation and conversion shared by audio and TTS."""
import math
import wave
from pathlib import Path


def read_g1_wav(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getcomptype()) != (16000, 1, 2, "NONE"):
            raise ValueError("G1 requires uncompressed PCM16 mono WAV at 16000 Hz")
        count = f.getnframes()
        data = f.readframes(count)
    if not data or len(data) != count * 2:
        raise ValueError("Empty or invalid PCM16 data")
    return data, 16000


def write_pcm16(path, data, sample_rate=16000):
    if not data or len(data) % 2 or sample_rate <= 0:
        raise ValueError("Invalid PCM16 data or rate")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(data)


def convert_samples(samples, source_rate, output_rate, norm_db=-1.5, gain_db=0.0):
    """Resample with anti-aliasing; produce signed little-endian PCM16 bytes."""
    import numpy as np
    from scipy.signal import resample_poly
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not x.size or not np.isfinite(x).all() or source_rate <= 0 or output_rate <= 0:
        raise ValueError("Invalid synthesis output")
    if source_rate != output_rate:
        divisor = math.gcd(source_rate, output_rate)
        x = resample_poly(x, output_rate // divisor, source_rate // divisor)
    peak = float(np.max(np.abs(x)))
    if peak > 1e-9:
        x = x * (10.0 ** ((norm_db + gain_db) / 20.0) / peak)
    return np.rint(np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()
