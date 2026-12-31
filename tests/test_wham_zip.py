import zipfile

import numpy as np

from data.audio_utils import TARGET_SR, encode_wav_int16
from data.ingest_wham_noise import ingest_wham_noise
from data.manifest import read_manifest
from data.shard_packer import TarShardReader


def test_ingest_wham_noise_streams_from_zip(tmp_path):
    zip_path = tmp_path / "wham_noise.zip"
    out_dir = tmp_path / "shards"
    rng = np.random.default_rng(7)

    with zipfile.ZipFile(zip_path, mode="w") as zf:
        for split, name in (("tr", "n1.wav"), ("cv", "n2.wav"), ("tt", "n3.wav")):
            wav = (0.15 * rng.standard_normal(int(TARGET_SR * 5.0))).astype(np.float32)
            zf.writestr(f"wham_noise/{split}/{name}", encode_wav_int16(wav, TARGET_SR))

    manifest_path = ingest_wham_noise(
        out_dir=out_dir,
        zip_path=zip_path,
        min_chunk_sec=4.0,
        chunk_sec=20.0,
    )
    records = read_manifest(manifest_path)
    assert len(records) == 3
    assert {r.split for r in records} == {"train", "val", "test"}
    assert all(r.kind == "noise" and r.source == "wham_noise" for r in records)

    with TarShardReader(out_dir) as reader:
        for rec in records:
            audio, sr = reader.read_wav(rec.shard, rec.member)
            assert sr == TARGET_SR
            assert audio.size == TARGET_SR * 5
