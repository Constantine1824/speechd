import numpy as np

from data.audio_utils import TARGET_SR, prepare_stem
from data.manifest import write_manifest
from data.shard_packer import ShardWriter, TarShardReader, existing_utt_ids, next_shard_index


def test_shard_writer_rotates_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    recs = []
    # Force shard rotation by setting a tiny max_shard_bytes.
    with ShardWriter(tmp_path, "speech-train", max_shard_bytes=1000) as writer:
        for i in range(3):
            wav, dbfs = prepare_stem(
                0.2 * np.sin(2 * np.pi * (200 + i * 80) * np.arange(8000) / TARGET_SR).astype(np.float32),
                TARGET_SR,
                trim=False,
            )
            recs.append(
                writer.add_stem(
                    utt_id=f"utt_{i}",
                    audio=wav,
                    source="synthetic",
                    speaker_id=f"spk:{i}",
                    split="train",
                    rms_dbfs=dbfs,
                    video_id=f"vid_{i}",
                )
            )
    assert len(recs) == 3
    assert len({r.shard for r in recs}) >= 2
    assert next_shard_index(tmp_path, "speech-train") == 3

    manifest_path = tmp_path / "manifest.jsonl"
    write_manifest(recs, manifest_path)
    assert existing_utt_ids(manifest_path) == {"utt_0", "utt_1", "utt_2"}

    with TarShardReader(tmp_path) as reader:
        for rec in recs:
            audio, sr = reader.read_wav(rec.shard, rec.member)
            assert sr == TARGET_SR
            assert audio.shape == (8000,)
            assert np.isfinite(audio).all()
