import pytest

from data.manifest import (
    StemRecord,
    assign_speaker_splits,
    format_manifest_stats,
    read_manifest,
    validate_manifest,
    write_manifest,
)


def _rec(utt_id: str, speaker_id: str, split: str = "train", kind: str = "speech") -> StemRecord:
    return StemRecord(
        utt_id=utt_id,
        source="librispeech" if kind == "speech" else "wham_noise",
        speaker_id=speaker_id,
        split=split,
        sample_rate=8000,
        duration_sec=4.0,
        rms_dbfs=-23.0,
        shard=f"{kind}-{split}-0000.tar",
        member=f"{utt_id}.wav",
        kind=kind,
    )


def test_manifest_roundtrip(tmp_path):
    records = [
        _rec("u1", "s1", "train"),
        _rec("u2", "s2", "val"),
        _rec("n1", "wham:1", "train", kind="noise"),
    ]
    path = tmp_path / "manifest.jsonl"
    assert write_manifest(records, path) == 3
    loaded = read_manifest(path)
    assert len(loaded) == 3
    assert loaded[0].utt_id == "u1"
    assert loaded[2].kind == "noise"
    validate_manifest(loaded, check_speaker_disjoint=True)


def test_validate_manifest_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="Duplicate utt_id"):
        validate_manifest([_rec("dup", "s1", "train"), _rec("dup", "s2", "val")])


def test_validate_manifest_rejects_speaker_leakage():
    with pytest.raises(ValueError, match="leakage"):
        validate_manifest([_rec("u1", "s1", "train"), _rec("u2", "s1", "val")])


def test_assign_speaker_splits_disjoint_and_deterministic():
    records = [
        _rec(f"u_{spk}_{i}", f"spk_{spk}")
        for spk in range(20)
        for i in range(3)
    ]
    assigned_a = assign_speaker_splits(records, val_frac=0.1, test_frac=0.1, seed=7)
    assigned_b = assign_speaker_splits(records, val_frac=0.1, test_frac=0.1, seed=7)
    assert [r.split for r in assigned_a] == [r.split for r in assigned_b]

    splits = {s: {r.speaker_id for r in assigned_a if r.split == s} for s in ("train", "val", "test")}
    assert splits["train"] and splits["val"] and splits["test"]
    assert not (splits["train"] & splits["val"])
    assert not (splits["train"] & splits["test"])
    assert not (splits["val"] & splits["test"])


def test_format_manifest_stats():
    text = format_manifest_stats([_rec("u1", "s1", "train"), _rec("u2", "s2", "val")])
    assert "Total: 2 clips" in text
    assert "speech:train" in text
    assert "speech:val" in text


def test_stem_record_rejects_nan_and_inf():
    bad_dur = StemRecord(
        utt_id="nan_dur",
        source="x",
        speaker_id="s1",
        split="train",
        sample_rate=8000,
        duration_sec=float("nan"),
        rms_dbfs=-20.0,
        shard="a.tar",
        member="a.wav",
    )
    with pytest.raises(ValueError, match="finite"):
        bad_dur.validate()

    bad_rms = StemRecord(
        utt_id="inf_rms",
        source="x",
        speaker_id="s1",
        split="train",
        sample_rate=8000,
        duration_sec=2.0,
        rms_dbfs=float("-inf"),
        shard="a.tar",
        member="a.wav",
    )
    with pytest.raises(ValueError, match="finite"):
        bad_rms.validate()


def test_write_manifest_atomic_preserves_existing_on_error(tmp_path):
    path = tmp_path / "manifest.jsonl"
    write_manifest([_rec("ok1", "s1", "train")], path)

    bad = StemRecord(
        utt_id="bad",
        source="x",
        speaker_id="s2",
        split="invalid_split",
        sample_rate=8000,
        duration_sec=1.0,
        rms_dbfs=-20.0,
        shard="a.tar",
        member="a.wav",
    )
    with pytest.raises(ValueError):
        write_manifest([_rec("ok2", "s2", "train"), bad], path, append=False)

    # Original file must still be intact.
    loaded = read_manifest(path)
    assert [r.utt_id for r in loaded] == ["ok1"]
