"""Pack normalized stems into Drive-friendly `.tar` shards and read them back."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from data.audio_utils import TARGET_SR, decode_wav_bytes, encode_wav_int16
from data.manifest import StemRecord, read_manifest


class ShardWriter:
    """Write `(wav, json)` stem pairs into size-capped `.tar` shards.

    Each shard holds compact 16-bit PCM WAV files plus small JSON sidecars,
    avoiding Google Drive's severe small-file I/O penalty.
    """

    def __init__(
        self,
        out_dir: str | Path,
        prefix: str,
        *,
        max_shard_bytes: int = 200 * 1024 * 1024,
        start_index: int = 0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_shard_bytes = max_shard_bytes
        self._shard_idx = start_index
        self._current_bytes = 0
        self._tar: tarfile.TarFile | None = None
        self._current_name: str = ""
        self.records: list[StemRecord] = []

    def _open_next_shard(self) -> None:
        self._close_current()
        self._current_name = f"{self.prefix}-{self._shard_idx:04d}.tar"
        self._tar = tarfile.open(self.out_dir / self._current_name, mode="w") #Not closed
        self._current_bytes = 0
        self._shard_idx += 1

    def _close_current(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None

    def _add_bytes(self, name: str, payload: bytes) -> None:
        assert self._tar is not None
        info = tarfile.TarInfo(name=name)
        info.size = len(payload)
        self._tar.addfile(info, io.BytesIO(payload))
        self._current_bytes += len(payload)

    def flush_and_rotate(self) -> None:
        """Close the active `.tar` shard (writing EOF blocks) so manifest writes are durable."""
        self._close_current()
        self._current_name = ""
        self._current_bytes = 0

    def add_stem(
        self,
        *,
        utt_id: str,
        audio: np.ndarray,
        source: str,
        speaker_id: str,
        split: str,
        rms_dbfs: float,
        sample_rate: int = TARGET_SR,
        kind: str = "speech",
        purity_verified: bool = True,
        video_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> StemRecord:
        wav_bytes = encode_wav_int16(audio, sample_rate=sample_rate)
        member = f"{utt_id}.wav"
        duration_sec = round(len(audio) / float(sample_rate), 4)
        # Estimate target shard name before rotating so invalid records never create empty tars.
        will_rotate = self._tar is None or (
            self._current_bytes > 0 and self._current_bytes + len(wav_bytes) + 1024 > self.max_shard_bytes
        )
        shard_name = f"{self.prefix}-{self._shard_idx:04d}.tar" if will_rotate else self._current_name

        rec = StemRecord(
            utt_id=utt_id,
            source=source,
            speaker_id=speaker_id,
            split=split,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            rms_dbfs=round(rms_dbfs, 3),
            shard=shard_name,
            member=member,
            kind=kind,
            purity_verified=purity_verified,
            video_id=video_id,
            metadata=dict(metadata or {}),
        )
        rec.validate()

        meta_bytes = json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=False).encode("utf-8")
        if will_rotate:
            self._open_next_shard()
        self._add_bytes(member, wav_bytes)
        self._add_bytes(f"{utt_id}.json", meta_bytes)
        self.records.append(rec)
        return rec

    def close(self) -> None:
        self._close_current()

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class TarShardReader:
    """Random-access reader for `.tar` shards with cached TarFile handles."""

    def __init__(self, shard_dir: str | Path) -> None:
        self.shard_dir = Path(shard_dir)
        self._handles: dict[str, tarfile.TarFile] = {}
        self._members: dict[str, dict[str, tarfile.TarInfo]] = {}

    def _get_shard(self, shard_name: str) -> tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]:
        if shard_name not in self._handles:
            path = self.shard_dir / shard_name
            tf = tarfile.open(path, mode="r") #Tarfile closed in class close function
            self._handles[shard_name] = tf
            self._members[shard_name] = {m.name: m for m in tf.getmembers() if m.isfile()}
        return self._handles[shard_name], self._members[shard_name]

    def read_bytes(self, shard_name: str, member: str) -> bytes:
        tf, index = self._get_shard(shard_name)
        info = index.get(member)
        if info is None:
            raise KeyError(f"Member {member!r} not found in shard {shard_name!r}")
        extracted = tf.extractfile(info)
        if extracted is None:
            raise OSError(f"Could not extract {member!r} from shard {shard_name!r}")
        return extracted.read()

    def read_wav(self, shard_name: str, member: str) -> tuple[np.ndarray, int]:
        return decode_wav_bytes(self.read_bytes(shard_name, member))

    def close(self) -> None:
        for tf in self._handles.values():
            tf.close()
        self._handles.clear()
        self._members.clear()

    def __enter__(self) -> TarShardReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def next_shard_index(out_dir: str | Path, prefix: str) -> int:
    """Return the next unused numeric shard index for `prefix-XXXX.tar`."""
    directory = Path(out_dir)
    if not directory.exists():
        return 0
    indices: list[int] = []
    for path in directory.glob(f"{prefix}-*.tar"):
        suffix = path.stem.removeprefix(f"{prefix}-")
        if suffix.isdigit():
            indices.append(int(suffix))
    return max(indices) + 1 if indices else 0


def existing_utt_ids(manifest_path: str | Path) -> set[str]:
    """Return already-packed utterance IDs from a manifest for resume safety."""
    return {r.utt_id for r in read_manifest(manifest_path)}


def existing_video_ids(manifest_path: str | Path) -> set[str]:
    """Return already-ingested YouTube video IDs from a manifest for deduplication."""
    return {r.video_id for r in read_manifest(manifest_path) if r.video_id}
