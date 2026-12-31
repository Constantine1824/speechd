"""Audio normalization, trimming, quality checks, and int16 WAV byte helpers."""

from __future__ import annotations

import io
import math

import numpy as np
import soundfile as sf

TARGET_SR = 8000
TARGET_DBFS = -23.0


def to_mono(audio: np.ndarray, *, channels_first: bool | None = None) -> np.ndarray:
    """Convert 1-D or 2-D audio array to 1-D contiguous float32 mono.

    Pass `channels_first=False` for `soundfile.read(..., always_2d=True)`
    `(samples, channels)` arrays so very short multi-channel clips like `(1, 2)`
    are averaged across channels rather than time.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr)
    if arr.ndim == 2:
        if channels_first is True:
            arr = arr.mean(axis=0)
        elif channels_first is False:
            arr = arr.mean(axis=1)
        elif arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
        return np.ascontiguousarray(arr, dtype=np.float32)
    raise ValueError(f"Expected 1-D or 2-D audio array, got shape {arr.shape}")


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SR,
    *,
    channels_first: bool | None = None,
) -> np.ndarray:
    """Resample 1-D mono float32 audio using torchaudio.functional.resample."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}")
    arr = to_mono(audio, channels_first=channels_first)
    if arr.size == 0 or orig_sr == target_sr:
        return arr
    import torch
    import torchaudio

    waveform = torch.from_numpy(arr).unsqueeze(0)
    resampled = torchaudio.functional.resample(waveform, orig_sr, target_sr)
    return np.ascontiguousarray(resampled.squeeze(0).numpy(), dtype=np.float32)


def compute_rms_dbfs(audio: np.ndarray, eps: float = 1e-9) -> float:
    """Compute RMS energy in dBFS (0 dBFS = unit-amplitude RMS)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms <= eps:
        return -120.0
    return 20.0 * math.log10(rms)


def normalize_rms(
    audio: np.ndarray,
    target_dbfs: float = TARGET_DBFS,
    peak_limit: float = 0.99,
    eps: float = 1e-9,
) -> np.ndarray:
    """Scale mono audio to target RMS dBFS, then peak-limit to prevent clipping."""
    arr = to_mono(audio)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms <= eps:
        return arr
    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = arr * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > peak_limit:
        scaled = scaled * (peak_limit / peak)
    return np.ascontiguousarray(scaled, dtype=np.float32)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    *,
    top_db: float = 35.0,
    frame_ms: float = 20.0,
    pad_ms: float = 30.0,
) -> np.ndarray:
    """Trim leading/trailing silence using a lightweight frame-energy threshold."""
    arr = to_mono(audio)
    if arr.size == 0:
        return arr
    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    if arr.size <= frame_len:
        return arr

    n_frames = arr.size // frame_len
    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    max_rms = float(np.max(rms))
    if max_rms <= 1e-9:
        return arr[:0]

    thresh = max_rms * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return arr[:0]

    pad = int(sample_rate * pad_ms / 1000.0)
    start = max(0, int(active[0]) * frame_len - pad)
    end = min(arr.size, int(active[-1] + 1) * frame_len + pad)
    return np.ascontiguousarray(arr[start:end], dtype=np.float32)


def check_audio_quality(
    audio: np.ndarray,
    sample_rate: int,
    *,
    min_duration_sec: float = 1.0,
    max_clip_ratio: float = 0.01,
    min_rms_dbfs: float = -50.0,
) -> tuple[bool, str | None]:
    """Validate audio array for NaNs, length, energy, and clipping."""
    if sample_rate <= 0:
        return False, "invalid sample_rate"
    if audio.size == 0:
        return False, "empty audio"
    if not np.isfinite(audio).all():
        return False, "contains NaN or inf"
    duration = audio.size / float(sample_rate)
    if duration < min_duration_sec:
        return False, f"too short ({duration:.2f}s < {min_duration_sec:.2f}s)"
    rms_dbfs = compute_rms_dbfs(audio)
    if rms_dbfs < min_rms_dbfs:
        return False, f"too quiet ({rms_dbfs:.1f} dBFS < {min_rms_dbfs:.1f} dBFS)"
    clip_ratio = float(np.mean(np.abs(audio) >= 0.999))
    if clip_ratio > max_clip_ratio:
        return False, f"excessive clipping ({clip_ratio:.3f} > {max_clip_ratio:.3f})"
    return True, None


def prepare_stem(
    audio: np.ndarray,
    orig_sr: int,
    *,
    target_sr: int = TARGET_SR,
    target_dbfs: float = TARGET_DBFS,
    trim: bool = True,
    min_duration_sec: float = 1.0,
    max_clip_ratio: float = 0.01,
    min_rms_dbfs: float = -50.0,
    channels_first: bool | None = None,
) -> tuple[np.ndarray, float]:
    """Mono downmix, resample, optionally trim silence, quality-check, and RMS normalize."""
    mono = resample_audio(
        to_mono(audio, channels_first=channels_first), orig_sr, target_sr
    )
    if trim:
        mono = trim_silence(mono, target_sr)
    ok, reason = check_audio_quality(
        mono,
        target_sr,
        min_duration_sec=min_duration_sec,
        max_clip_ratio=max_clip_ratio,
        min_rms_dbfs=min_rms_dbfs,
    )
    if not ok:
        raise ValueError(f"Rejected audio stem: {reason}")
    normalized = normalize_rms(mono, target_dbfs=target_dbfs)
    return normalized, compute_rms_dbfs(normalized)


def chunk_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    chunk_sec: float = 20.0,
    min_chunk_sec: float = 4.0,
) -> list[np.ndarray]:
    """Split a long mono array into non-overlapping chunks."""
    arr = to_mono(audio)
    chunk_len = max(1, int(round(chunk_sec * sample_rate)))
    min_len = max(1, int(round(min_chunk_sec * sample_rate)))
    chunks: list[np.ndarray] = []
    for start in range(0, arr.size, chunk_len):
        piece = arr[start : start + chunk_len]
        if piece.size >= min_len:
            chunks.append(np.ascontiguousarray(piece, dtype=np.float32))
    return chunks


def encode_wav_int16(audio: np.ndarray, sample_rate: int = TARGET_SR) -> bytes:
    """Encode mono float32 audio [-1, 1] into compact 16-bit PCM WAV bytes."""
    arr = np.clip(to_mono(audio), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes into (float32 mono array, sample_rate)."""
    buf = io.BytesIO(data)
    audio, sr = sf.read(buf, dtype="float32", always_2d=False)
    return to_mono(audio), int(sr)
