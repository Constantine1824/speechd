import builtins
import sys
import types

import numpy as np
import pytest
import soundfile as sf

import data.download as dl
import data.ingest_youtube as yt
from data.audio_utils import TARGET_SR, resample_audio, to_mono
from data.ingest_librispeech import ingest_librispeech
from data.ingest_wham_noise import _match_split
from data.manifest import read_manifest, validate_manifest


def test_to_mono_short_stereo_channels_last():
    # 1-sample stereo array from soundfile: shape (samples=1, channels=2).
    arr = np.array([[0.2, 0.8]], dtype=np.float32)
    mono = to_mono(arr, channels_first=False)
    assert mono.shape == (1,)
    assert np.isclose(mono[0], 0.5)


def test_resample_audio_rejects_bad_sr():
    with pytest.raises(ValueError, match="positive"):
        resample_audio(np.zeros(100, dtype=np.float32), 0, TARGET_SR)


def test_wham_match_split_ignores_filename():
    assert _match_split("wham_noise/cv/track_tr_01.wav", {"tr", "cv", "tt"}) == "cv"
    assert _match_split("other/tr_noise.wav", {"tr", "cv", "tt"}) is None


def test_progress_raises_when_tqdm_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("tqdm"):
            raise ImportError("no tqdm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="tqdm is required"):
        dl.progress([1, 2, 3])


def test_librispeech_resume_preserves_speaker_splits(tmp_path):
    ls_root = tmp_path / "LibriSpeech" / "train-clean-100"
    out_dir = tmp_path / "shards"
    t = np.arange(TARGET_SR * 2, dtype=np.float32) / TARGET_SR
    tone = 0.2 * np.sin(2 * np.pi * 300.0 * t)

    # First batch: 6 speakers, 1 utterance each.
    for spk in range(6):
        chap = ls_root / f"10{spk}" / "1000"
        chap.mkdir(parents=True)
        sf.write(chap / f"10{spk}-1000-0000.wav", tone, TARGET_SR)

    m_path = ingest_librispeech(
        tmp_path / "LibriSpeech",
        out_dir,
        subsets=["train-clean-100"],
        val_frac=0.2,
        test_frac=0.2,
        seed=42,
    )
    first = read_manifest(m_path)
    first_splits = {r.speaker_id: r.split for r in first}
    assert len({"train", "val", "test"} & set(first_splits.values())) == 3

    # Add a second utterance for every speaker (including val/test) and resume.
    for spk in range(6):
        chap = ls_root / f"10{spk}" / "1000"
        sf.write(chap / f"10{spk}-1000-0001.wav", tone, TARGET_SR)

    ingest_librispeech(
        tmp_path / "LibriSpeech",
        out_dir,
        subsets=["train-clean-100"],
        val_frac=0.2,
        test_frac=0.2,
        seed=42,
    )
    second = read_manifest(m_path)
    assert len(second) == 12
    validate_manifest(second, check_speaker_disjoint=True)
    for rec in second:
        assert rec.split == first_splits[rec.speaker_id]


def test_youtube_logger_catches_bot_challenge_with_ignoreerrors(monkeypatch):
    class FakeYDL:
        def __init__(self, opts):
            self.logger = opts["logger"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, target, download=False):
            self.logger.error("ERROR: Sign in to confirm you're not a bot")
            return None

    fake_mod = types.SimpleNamespace(YoutubeDL=FakeYDL)
    monkeypatch.setattr(yt, "_import_ytdlp", lambda: fake_mod)
    with pytest.raises(RuntimeError, match="bot/sign-in challenge"):
        yt._extract_with_backoff({"ignoreerrors": True}, "https://youtu.be/x", download=False)


def test_youtube_seen_ledger_roundtrip(tmp_path):
    ledger = tmp_path / "youtube_seen.jsonl"
    assert yt._load_seen_ledger(ledger) == set()
    yt._append_seen_ledger(ledger, "vid1", "ingested:eval")
    yt._append_seen_ledger(ledger, "vid2", "skipped", "low speech")
    assert yt._load_seen_ledger(ledger) == {"vid1", "vid2"}


def test_ytdlp_progress_hook_handles_edge_cases_and_closes(monkeypatch):
    events = []

    class FakeBar:
        def __init__(self, **kwargs):
            self.total = kwargs["total"]
            self.n = 0
            self.closed = False
            events.append(("open", self.total))

        def update(self, delta):
            self.n += delta
            events.append(("update", delta))

        def reset(self, total=None):
            self.n = 0
            self.total = total
            events.append(("reset", total))

        def close(self):
            self.closed = True
            events.append(("close", self.n))

    bars = []

    def fake_progress(iterable=None, **kwargs):
        bar = FakeBar(**kwargs)
        bars.append(bar)
        return bar

    monkeypatch.setattr(yt, "progress", fake_progress)
    hook, close = yt._make_ytdlp_progress_hook()

    # total_bytes=None initially, then total appears, then bytes decrease (retry), then close().
    hook({"status": "downloading", "downloaded_bytes": 100, "total_bytes": None, "filename": "a.webm"})
    hook({"status": "downloading", "downloaded_bytes": 250, "total_bytes": 500})
    hook({"status": "downloading", "downloaded_bytes": 50, "total_bytes": 500})
    close()
    close()  # idempotent
    assert bars[0].closed is True
    assert bars[0].n == 50
    assert events == [("open", None), ("update", 100), ("update", 150), ("reset", 500), ("update", 50), ("close", 50)]

    # status="error" closes cleanly too.
    hook({"status": "downloading", "downloaded_bytes": 10, "total_bytes": 20, "filename": "b.webm"})
    hook({"status": "error"})
    assert bars[1].closed is True
