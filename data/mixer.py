"""Synthetic multi-speaker mixer supporting arbitrary num_sources and optional noise."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
import torch

from data.download import progress
from data.manifest import StemRecord
from data.shard_packer import TarShardReader


def _to_tensor_1d(x: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.detach().float()
    else:
        t = torch.from_numpy(np.asarray(x, dtype=np.float32))
    if t.ndim != 1:
        raise ValueError(f"Expected 1-D waveform, got shape {tuple(t.shape)}")
    return t


def _rms(x: torch.Tensor, eps: float = 1e-8) -> float:
    if x.numel() == 0:
        return 0.0
    return float(torch.sqrt(torch.mean(x * x)).item()) + eps


def _fit_length(
    wav: torch.Tensor,
    target_len: int,
    rng: random.Random,
    *,
    loop_if_short: bool = False,
) -> torch.Tensor:
    n = wav.numel()
    if n == target_len:
        return wav.clone()
    if n > target_len:
        start = rng.randint(0, n - target_len)
        return wav[start : start + target_len].clone()
    if loop_if_short and n > 0:
        repeats = (target_len + n - 1) // n
        return wav.repeat(repeats)[:target_len].clone()
    out = torch.zeros(target_len, dtype=torch.float32)
    out[:n] = wav
    return out


def mix_stems(
    stems: Sequence[np.ndarray | torch.Tensor],
    *,
    snr_range_db: tuple[float, float] = (-5.0, 5.0),
    overlap_ratio_range: tuple[float, float] = (0.5, 1.0),
    gain_scale: bool = True,
    polarity_flip_prob: float = 0.0,
    noise: np.ndarray | torch.Tensor | None = None,
    noise_snr_db: tuple[float, float] = (5.0, 20.0),
    target_length: int | None = None,
    peak_limit: float = 0.99,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mix N single-speaker stems (and optional background noise).

    Parameters
    ----------
    stems               : sequence of 1-D waveforms (length >= 2)
    snr_range_db        : per-speaker relative SNR range (dB) vs. stem 0
    overlap_ratio_range : fraction of window overlapped by speakers 1..N-1
    gain_scale          : if True, randomize relative speaker SNRs
    polarity_flip_prob  : probability of flipping sign on each stem
    noise               : optional background noise waveform; added ONLY to
                          `mixture`, never to `sources`, so models learn
                          joint separation + denoising
    noise_snr_db        : noise SNR range (dB) relative to the clean mixture
    target_length       : output length T in samples (defaults to max stem len)
    peak_limit          : if peak exceeds this, scale mixture AND sources by
                          the same factor so relative levels stay exact
    rng                 : optional Python Random instance for deterministic mixes

    Returns
    -------
    (mixture, sources) with shapes `(T,)` and `(num_sources, T)`.
    """
    if len(stems) < 2:
        raise ValueError(f"mix_stems requires at least 2 stems, got {len(stems)}")
    lo_ov, hi_ov = overlap_ratio_range
    if not (0.0 <= lo_ov <= hi_ov <= 1.0):
        raise ValueError(f"overlap_ratio_range must satisfy 0 <= lo <= hi <= 1, got {overlap_ratio_range}")

    gen = rng if rng is not None else random.Random()
    raw = [_to_tensor_1d(s) for s in stems]
    t_len = int(target_length) if target_length is not None else max(w.numel() for w in raw)
    if t_len <= 0:
        raise ValueError("target_length must be positive")

    placed: list[torch.Tensor] = []
    ref_rms: float | None = None

    for idx, wav in enumerate(raw):
        if polarity_flip_prob > 0.0 and gen.random() < polarity_flip_prob:
            wav = -wav

        if idx == 0:
            aligned = _fit_length(wav, t_len, gen, loop_if_short=False)
            ref_rms = _rms(aligned)
        else:
            overlap = gen.uniform(lo_ov, hi_ov)
            active_len = max(1, min(t_len, int(round(overlap * t_len))))
            piece = _fit_length(wav, active_len, gen, loop_if_short=False)
            aligned = torch.zeros(t_len, dtype=torch.float32)
            # Place either at the start or end so partial overlaps stay natural.
            if active_len < t_len and gen.random() < 0.5:
                aligned[t_len - active_len :] = piece
            else:
                aligned[:active_len] = piece

            if gain_scale and ref_rms is not None and ref_rms > 1e-7:
                cur_rms = _rms(aligned)
                if cur_rms > 1e-7:
                    target_snr = gen.uniform(snr_range_db[0], snr_range_db[1])
                    desired_rms = ref_rms * (10.0 ** (target_snr / 20.0))
                    aligned = aligned * (desired_rms / cur_rms)

        placed.append(aligned)

    sources = torch.stack(placed, dim=0)  # (num_sources, T)
    mixture = sources.sum(dim=0)  # (T,)

    if noise is not None:
        noise_wav = _fit_length(_to_tensor_1d(noise), t_len, gen, loop_if_short=True)
        n_rms = _rms(noise_wav)
        m_rms = _rms(mixture)
        if n_rms > 1e-7 and m_rms > 1e-7:
            snr_db = gen.uniform(noise_snr_db[0], noise_snr_db[1])
            desired_n_rms = m_rms * (10.0 ** (-snr_db / 20.0))
            mixture = mixture + noise_wav * (desired_n_rms / n_rms)

    # Apply one shared scalar gain if needed so `mixture == sources.sum(0)`
    # remains exact in the noise-free case.
    peak = max(float(mixture.abs().max().item()), float(sources.abs().max().item()))
    if peak_limit > 0 and peak > peak_limit:
        scale = peak_limit / peak
        mixture = mixture * scale
        sources = sources * scale

    return mixture, sources


def build_fixed_eval_set(
    speech_records: Sequence[StemRecord],
    shard_dir: str | Path,
    out_dir: str | Path,
    *,
    num_mixtures: int = 200,
    num_sources: int = 2,
    duration_sec: float = 4.0,
    sample_rate: int = 8000,
    noise_records: Sequence[StemRecord] | None = None,
    noise_prob: float = 0.0,
    noise_snr_db: tuple[float, float] = (5.0, 20.0),
    snr_range_db: tuple[float, float] = (-5.0, 5.0),
    overlap_ratio_range: tuple[float, float] = (0.7, 1.0),
    seed: int = 42,
) -> Path:
    """Create a deterministic fixed mixture + stem eval set on disk.

    Writes `mix_XXXX/mixture.wav`, `mix_XXXX/s0.wav` .. `s{K-1}.wav`, and
    `eval_manifest.jsonl` inside `out_dir`.
    """
    if num_sources < 2:
        raise ValueError("num_sources must be at least 2")
    if noise_prob > 0.0 and not noise_records:
        raise ValueError("noise_records must be provided when noise_prob > 0")

    by_speaker: dict[str, list[StemRecord]] = {}
    for rec in speech_records:
        if rec.kind != "speech":
            continue
        if rec.sample_rate != sample_rate:
            raise ValueError(
                f"Speech record {rec.utt_id} has sample_rate={rec.sample_rate}, expected {sample_rate}"
            )
        by_speaker.setdefault(rec.speaker_id, []).append(rec)

    if noise_records:
        for rec in noise_records:
            if rec.sample_rate != sample_rate:
                raise ValueError(
                    f"Noise record {rec.utt_id} has sample_rate={rec.sample_rate}, expected {sample_rate}"
                )

    speakers = sorted(by_speaker.keys())
    if len(speakers) < num_sources:
        raise ValueError(
            f"Need at least {num_sources} distinct speakers to build eval set, got {len(speakers)}"
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "eval_manifest.jsonl"
    target_len = int(round(duration_sec * sample_rate))
    rng = random.Random(seed)
    reader = TarShardReader(shard_dir)

    fd, tmp_name = tempfile.mkstemp(dir=out_path, prefix=".eval_manifest.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for idx in progress(range(num_mixtures), desc="Building fixed eval set", unit="mix"):
                chosen_spks = rng.sample(speakers, num_sources)
                chosen_recs = [rng.choice(by_speaker[spk]) for spk in chosen_spks]
                stems = [reader.read_wav(r.shard, r.member)[0] for r in chosen_recs]

                noise_wav = None
                noise_id = None
                if noise_records and rng.random() < noise_prob:
                    n_rec = rng.choice(noise_records)
                    noise_wav = reader.read_wav(n_rec.shard, n_rec.member)[0]
                    noise_id = n_rec.utt_id

                mix, srcs = mix_stems(
                    stems,
                    snr_range_db=snr_range_db,
                    overlap_ratio_range=overlap_ratio_range,
                    noise=noise_wav,
                    noise_snr_db=noise_snr_db,
                    target_length=target_len,
                    rng=rng,
                )

                mix_id = f"mix_{idx:05d}"
                item_dir = out_path / mix_id
                item_dir.mkdir(parents=True, exist_ok=True)

                mix_file = item_dir / "mixture.wav"
                sf.write(mix_file, mix.numpy(), sample_rate, subtype="PCM_16")

                source_files: list[str] = []
                for s_idx in range(num_sources):
                    s_file = item_dir / f"s{s_idx}.wav"
                    sf.write(s_file, srcs[s_idx].numpy(), sample_rate, subtype="PCM_16")
                    source_files.append(str(s_file.relative_to(out_path)).replace("\\", "/"))

                entry = {
                    "mix_id": mix_id,
                    "mixture": str(mix_file.relative_to(out_path)).replace("\\", "/"),
                    "sources": source_files,
                    "speaker_ids": chosen_spks,
                    "utt_ids": [r.utt_id for r in chosen_recs],
                    "noise_id": noise_id,
                    "sample_rate": sample_rate,
                    "duration_sec": duration_sec,
                }
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, manifest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        reader.close()

    return manifest_path
