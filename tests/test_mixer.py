import json
import random

import numpy as np
import pytest
import torch

from data.audio_utils import TARGET_SR, prepare_stem
from data.mixer import build_fixed_eval_set, mix_stems
from data.shard_packer import ShardWriter


def _tone(freq: float, sec: float = 4.0, sr: int = TARGET_SR) -> np.ndarray:
    t = np.arange(int(sec * sr), dtype=np.float32) / sr
    return 0.2 * np.sin(2.0 * np.pi * freq * t)


def test_mix_stems_exact_sum_without_noise():
    s1, s2 = _tone(220.0), _tone(440.0)
    mix, sources = mix_stems(
        [s1, s2],
        overlap_ratio_range=(1.0, 1.0),
        gain_scale=False,
        noise=None,
        target_length=len(s1),
        rng=random.Random(1),
    )
    assert mix.shape == (len(s1),)
    assert sources.shape == (2, len(s1))
    assert torch.allclose(mix, sources.sum(dim=0), atol=1e-6)


def test_mix_stems_supports_three_sources():
    stems = [_tone(200.0), _tone(350.0), _tone(500.0)]
    mix, sources = mix_stems(
        stems,
        overlap_ratio_range=(0.6, 1.0),
        target_length=16000,
        rng=random.Random(42),
    )
    assert mix.shape == (16000,)
    assert sources.shape == (3, 16000)
    assert torch.allclose(mix, sources.sum(dim=0), atol=1e-5)


def test_mix_stems_noise_added_only_to_mixture():
    s1, s2 = _tone(220.0), _tone(440.0)
    rng_noise = np.random.default_rng(0)
    noise = 0.05 * rng_noise.standard_normal(len(s1)).astype(np.float32)

    mix, sources = mix_stems(
        [s1, s2],
        overlap_ratio_range=(1.0, 1.0),
        gain_scale=False,
        noise=noise,
        noise_snr_db=(10.0, 10.0),
        target_length=len(s1),
        rng=random.Random(3),
    )
    diff = mix - sources.sum(dim=0)
    assert float(diff.abs().max()) > 1e-4  # noise is present in mixture only


def test_mix_stems_deterministic_with_seed():
    stems = [_tone(220.0), _tone(330.0)]
    m1, src1 = mix_stems(stems, target_length=8000, rng=random.Random(99))
    m2, src2 = mix_stems(stems, target_length=8000, rng=random.Random(99))
    assert torch.allclose(m1, m2)
    assert torch.allclose(src1, src2)


def test_mix_stems_rejects_single_stem():
    with pytest.raises(ValueError, match="at least 2"):
        mix_stems([_tone(220.0)])


def test_build_fixed_eval_set(tmp_path):
    shard_dir = tmp_path / "shards"
    eval_dir = tmp_path / "eval"
    records = []
    with ShardWriter(shard_dir, "speech-val") as writer:
        for spk in ("a", "b", "c"):
            wav, dbfs = prepare_stem(_tone(220.0 + 50 * ord(spk)), TARGET_SR, trim=False)
            records.append(
                writer.add_stem(
                    utt_id=f"u_{spk}",
                    audio=wav,
                    source="synthetic",
                    speaker_id=f"spk:{spk}",
                    split="val",
                    rms_dbfs=dbfs,
                )
            )

    manifest_path = build_fixed_eval_set(
        records,
        shard_dir,
        eval_dir,
        num_mixtures=4,
        num_sources=2,
        duration_sec=2.0,
        seed=123,
    )
    lines = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    for row in lines:
        assert len(set(row["speaker_ids"])) == 2
        assert (eval_dir / row["mixture"]).is_file()
        assert all((eval_dir / s).is_file() for s in row["sources"])


def test_mix_stems_silent_first_stem_does_not_collapse_second():
    silent = np.zeros(8000, dtype=np.float32)
    tone = _tone(440.0, sec=1.0)
    _, sources = mix_stems(
        [silent, tone],
        overlap_ratio_range=(1.0, 1.0),
        gain_scale=True,
        target_length=8000,
        rng=random.Random(5),
    )
    assert float(sources[1].abs().max()) > 0.05


def test_build_fixed_eval_set_rejects_wrong_sample_rate(tmp_path):
    shard_dir = tmp_path / "shards"
    records = []
    with ShardWriter(shard_dir, "speech-val") as writer:
        for spk in ("a", "b"):
            wav, dbfs = prepare_stem(_tone(220.0, sr=16000), 16000, target_sr=16000, trim=False)
            records.append(
                writer.add_stem(
                    utt_id=f"u_{spk}",
                    audio=wav,
                    source="synthetic",
                    speaker_id=f"spk:{spk}",
                    split="val",
                    rms_dbfs=dbfs,
                    sample_rate=16000,
                )
            )
    with pytest.raises(ValueError, match="sample_rate"):
        build_fixed_eval_set(records, shard_dir, tmp_path / "eval", sample_rate=8000, num_mixtures=1)
