"""Ingest WHAM! background noise audio into 8 kHz mono int16 `.tar` shards.

Supports three input modes:
  1. `--download`: downloads `wham_noise.zip` with HTTP Range resume, streams
     audio directly from the archive (avoiding the ~35 GB unzipped footprint),
     packs 8 kHz mono int16 shards, and removes the zip unless `--keep-zip`.
  2. `--zip <path>`: streams directly from an already-downloaded zip archive.
  3. `--root <dir>`: reads from an already-extracted `wham_noise/` directory.
"""

from __future__ import annotations

import argparse
import io
import tempfile
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf

from data.audio_utils import TARGET_DBFS, TARGET_SR, chunk_audio, prepare_stem
from data.download import download_file, progress
from data.manifest import format_manifest_stats, read_manifest, write_manifest
from data.shard_packer import ShardWriter, existing_utt_ids, next_shard_index

WHAM_NOISE_URL = "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip"

WHAM_SPLIT_MAP = {
    "tr": "train",
    "cv": "val",
    "tt": "test",
}


def _match_split(member_name: str, wanted: set[str]) -> str | None:
    """Match split dir strictly in parent directory components (never filename)."""
    dir_parts = Path(member_name).parts[:-1]
    for part in dir_parts:
        if part in wanted:
            return part
    return None


def _iter_extracted_splits(
    root: Path, splits: list[str]
) -> Iterator[tuple[str, str, str, int, Iterator[tuple[str, np.ndarray, int]]]]:
    for subdir in splits:
        split_dir = root / subdir
        if not split_dir.is_dir():
            continue
        split = WHAM_SPLIT_MAP[subdir]
        files = sorted(split_dir.rglob("*.wav")) or sorted(split_dir.rglob("*.flac"))
        print(f"[wham_noise] {subdir} ({split}): {len(files)} file(s)")

        def _gen(paths: list[Path] = files) -> Iterator[tuple[str, np.ndarray, int]]:
            for path in paths:
                raw_audio, orig_sr = sf.read(path, dtype="float32", always_2d=True)
                yield path.stem, raw_audio, int(orig_sr)

        yield subdir, subdir, split, len(files), _gen()


def _iter_zip_splits(
    zip_path: Path, splits: list[str]
) -> Iterator[tuple[str, str, str, int, Iterator[tuple[str, np.ndarray, int]]]]:
    wanted = set(splits)
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        members = sorted(
            m for m in zf.namelist() if m.lower().endswith((".wav", ".flac")) and "__MACOSX" not in m
        )
        by_split: dict[str, list[str]] = {s: [] for s in splits}
        for name in members:
            matched = _match_split(name, wanted)
            if matched is not None:
                by_split[matched].append(name)

        for subdir in splits:
            split = WHAM_SPLIT_MAP[subdir]
            entries = by_split.get(subdir, [])
            print(f"[wham_noise] zip:{subdir} ({split}): {len(entries)} file(s)")

            def _gen(names: list[str] = entries) -> Iterator[tuple[str, np.ndarray, int]]:
                for member in names:
                    raw_bytes = zf.read(member)
                    raw_audio, orig_sr = sf.read(
                        io.BytesIO(raw_bytes), dtype="float32", always_2d=True
                    )
                    yield Path(member).stem, raw_audio, int(orig_sr)

            yield f"zip:{subdir}", subdir, split, len(entries), _gen()


def extract_wham_splits(zip_path: str | Path, out_dir: str | Path, splits: list[str]) -> Path:
    """Extract only the requested split folders (`tr`/`cv`/`tt`) from `wham_noise.zip`."""
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    wanted = set(splits)
    extracted = 0

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        infos = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and "__MACOSX" not in info.filename
            and _match_split(info.filename, wanted) is not None
        ]
        for info in progress(infos, desc=f"Extracting WHAM! {','.join(splits)}", unit="file"):
            target = (dest / info.filename).resolve()
            if dest not in target.parents:
                raise ValueError(f"Blocked unsafe zip member path: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted += 1

    print(f"[wham_noise] Extracted {extracted} file(s) for splits={splits} -> {dest}")
    if (dest / "wham_noise").is_dir():
        return dest / "wham_noise"
    return dest


def ingest_wham_noise(
    out_dir: str | Path,
    *,
    root_dir: str | Path | None = None,
    zip_path: str | Path | None = None,
    download: bool = False,
    download_url: str = WHAM_NOISE_URL,
    work_dir: str | Path | None = None,
    keep_zip: bool = False,
    splits: list[str] | None = None,
    manifest_path: str | Path | None = None,
    target_sr: int = TARGET_SR,
    target_dbfs: float = TARGET_DBFS,
    chunk_sec: float = 20.0,
    min_chunk_sec: float = 4.0,
    max_shard_mb: int = 200,
    max_files: int | None = None,
) -> Path:
    """Pack WHAM! noise (`tr`/`cv`/`tt`) into `noise-{split}-*.tar` shards.

    Noise clips are NOT silence-trimmed so low-energy ambient backgrounds remain
    intact. Flushes each split's shard and appends to `manifest.jsonl` once that
    split completes so progress survives mid-run disconnects.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m_path = Path(manifest_path) if manifest_path else out / "manifest.jsonl"
    chosen_splits = splits or list(WHAM_SPLIT_MAP.keys())
    for s in chosen_splits:
        if s not in WHAM_SPLIT_MAP:
            raise ValueError(f"Invalid WHAM split {s!r}; expected one of {list(WHAM_SPLIT_MAP)}")

    downloaded_zip = False
    active_zip: Path | None = Path(zip_path) if zip_path else None
    temp_work_dir: Path | None = None

    if download and root_dir is None and active_zip is None:
        # Default to local temp dir rather than <out> so the ~17 GB zip doesn't land on Drive.
        wdir = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / "speechsep_wham"
        if work_dir is None:
            temp_work_dir = wdir
        active_zip = download_file(
            download_url, wdir / "wham_noise.zip", resume=True, desc="wham_noise.zip"
        )
        downloaded_zip = True

    if root_dir is not None:
        root = Path(root_dir)
        if not any((root / s).is_dir() for s in chosen_splits):
            raise ValueError(f"No WHAM! split folders {chosen_splits} found under {root}")
        split_iter = _iter_extracted_splits(root, chosen_splits)
    elif active_zip is not None:
        if not active_zip.is_file():
            raise FileNotFoundError(f"WHAM! zip archive not found: {active_zip}")
        split_iter = _iter_zip_splits(active_zip, chosen_splits)
    else:
        raise ValueError("Provide --root, --zip, or --download")

    seen_ids = existing_utt_ids(m_path)
    writers: dict[str, ShardWriter] = {}
    pending_by_split: dict[str, list] = {}
    total_packed = 0
    packed_live = 0
    skipped = 0
    rejected = 0
    processed_files = 0
    max_shard_bytes = max_shard_mb * 1024 * 1024
    last_split: str | None = None

    def _flush_split(split_name: str) -> None:
        nonlocal total_packed
        prefix = f"noise-{split_name}"
        if prefix in writers:
            writers[prefix].flush_and_rotate()
        recs = pending_by_split.pop(split_name, [])
        if recs:
            write_manifest(recs, m_path, append=True)
            total_packed += len(recs)

    try:
        for label, subdir, split, total, items in split_iter:
            if max_files is not None and processed_files >= max_files:
                break
            if last_split is not None and split != last_split:
                _flush_split(last_split)
            last_split = split

            prefix = f"noise-{split}"
            if prefix not in writers:
                writers[prefix] = ShardWriter(
                    out,
                    prefix,
                    max_shard_bytes=max_shard_bytes,
                    start_index=next_shard_index(out, prefix),
                )
            writer = writers[prefix]
            split_total = (
                min(total, max_files - processed_files) if max_files is not None else total
            )

            with progress(
                items, total=split_total, desc=f"WHAM! {label}", unit="file", leave=True
            ) as bar:
                for idx, (stem, raw_audio, orig_sr) in enumerate(bar, 1):
                    try:
                        full_noise, _ = prepare_stem(
                            raw_audio,
                            orig_sr,
                            target_sr=target_sr,
                            target_dbfs=target_dbfs,
                            trim=False,
                            min_duration_sec=min_chunk_sec,
                            min_rms_dbfs=-65.0,
                            channels_first=False,
                        )
                    except ValueError:
                        rejected += 1
                    else:
                        chunks = chunk_audio(
                            full_noise,
                            target_sr,
                            chunk_sec=chunk_sec,
                            min_chunk_sec=min_chunk_sec,
                        )
                        group_id = f"wham:{stem}"
                        for c_idx, piece in enumerate(chunks):
                            utt_id = f"wham_{split}_{stem}_{c_idx:03d}"
                            if utt_id in seen_ids:
                                skipped += 1
                                continue
                            try:
                                chunk_norm, rms_dbfs = prepare_stem(
                                    piece,
                                    target_sr,
                                    target_sr=target_sr,
                                    target_dbfs=target_dbfs,
                                    trim=False,
                                    min_duration_sec=min_chunk_sec,
                                    min_rms_dbfs=-65.0,
                                )
                            except ValueError:
                                rejected += 1
                                continue

                            rec = writer.add_stem(
                                utt_id=utt_id,
                                audio=chunk_norm,
                                source="wham_noise",
                                speaker_id=group_id,
                                split=split,
                                rms_dbfs=rms_dbfs,
                                sample_rate=target_sr,
                                kind="noise",
                                purity_verified=True,
                                metadata={"orig_split": subdir},
                            )
                            pending_by_split.setdefault(split, []).append(rec)
                            seen_ids.add(utt_id)
                            packed_live += 1

                        processed_files += 1

                    if idx % 20 == 0 or idx == split_total:
                        bar.set_postfix(packed=packed_live, skipped=skipped, rejected=rejected)
                    if max_files is not None and processed_files >= max_files:
                        bar.set_postfix(packed=packed_live, skipped=skipped, rejected=rejected)
                        break
    finally:
        for split_name in list(pending_by_split.keys()) + (
            [last_split] if last_split else []
        ):
            _flush_split(split_name)
        for w in writers.values():
            w.close()

    all_records = read_manifest(m_path)
    print(
        f"[wham_noise] Packed {total_packed} new noise chunk(s) "
        f"(skipped={skipped}, rejected={rejected}) -> {m_path}"
    )
    if all_records:
        print(format_manifest_stats(all_records))

    if downloaded_zip and not keep_zip and active_zip and active_zip.is_file():
        active_zip.unlink()
        print(f"[wham_noise] Deleted temporary archive: {active_zip}")
        if temp_work_dir is not None and temp_work_dir.is_dir():
            try:
                temp_work_dir.rmdir()
            except OSError:
                pass
    return m_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download & pack WHAM! noise into 8 kHz .tar shards")
    parser.add_argument("--root", default=None, help="Path to extracted wham_noise directory")
    parser.add_argument("--zip", dest="zip_path", default=None, help="Path to downloaded wham_noise.zip")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Automatically download wham_noise.zip and stream directly into shards",
    )
    parser.add_argument("--url", default=WHAM_NOISE_URL, help="Override WHAM! noise zip URL")
    parser.add_argument("--work-dir", default=None, help="Temp directory for downloaded zip (default: OS temp)")
    parser.add_argument("--keep-zip", action="store_true", help="Keep downloaded zip after packing")
    parser.add_argument("--splits", nargs="*", default=None, help="Splits to pack: tr cv tt (default: all)")
    parser.add_argument("--out", required=True, help="Output shard directory")
    parser.add_argument("--manifest", default=None, help="Manifest JSONL path (default: <out>/manifest.jsonl)")
    parser.add_argument("--sr", type=int, default=TARGET_SR, help="Target sample rate (default: 8000)")
    parser.add_argument("--chunk-sec", type=float, default=20.0, help="Noise chunk length in seconds")
    parser.add_argument("--min-chunk-sec", type=float, default=4.0, help="Minimum noise chunk length")
    parser.add_argument("--max-shard-mb", type=int, default=200, help="Max shard size in MB")
    parser.add_argument("--max-files", type=int, default=None, help="Optional cap for quick dry-runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ingest_wham_noise(
        out_dir=args.out,
        root_dir=args.root,
        zip_path=args.zip_path,
        download=args.download,
        download_url=args.url,
        work_dir=args.work_dir,
        keep_zip=args.keep_zip,
        splits=args.splits,
        manifest_path=args.manifest,
        target_sr=args.sr,
        chunk_sec=args.chunk_sec,
        min_chunk_sec=args.min_chunk_sec,
        max_shard_mb=args.max_shard_mb,
        max_files=args.max_files,
    )


if __name__ == "__main__":
    main()
