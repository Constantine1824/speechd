"""Ingest extracted LibriSpeech folders into 8 kHz mono int16 `.tar` shards."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict
from pathlib import Path

import soundfile as sf

from data.audio_utils import TARGET_DBFS, TARGET_SR, prepare_stem
from data.download import progress
from data.manifest import (
    StemRecord,
    format_manifest_stats,
    read_manifest,
    validate_manifest,
    write_manifest,
)
from data.shard_packer import ShardWriter, existing_utt_ids, next_shard_index

DEFAULT_SPLIT_MAP = {
    "train-clean-100": "train",
    "train-clean-360": "train",
    "train-other-500": "train",
    "dev-clean": "val",
    "dev-other": "val",
    "test-clean": "test",
    "test-other": "test",
}


def _iter_audio_files(subset_dir: Path) -> list[Path]:
    files = sorted(subset_dir.rglob("*.flac"))
    if not files:
        files = sorted(subset_dir.rglob("*.wav"))
    return files


def _assign_preserving_existing(
    existing: list[StemRecord],
    new_records: list[StemRecord],
    *,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> list[StemRecord]:
    """Assign speaker-disjoint splits without moving already-assigned speakers.

    Fixes resume leakage: speakers already present in `existing` keep their
    original split; only unseen LibriSpeech speakers are assigned to
    train/val/test.
    """
    existing_map: dict[str, str] = {
        r.speaker_id: r.split for r in existing if r.source == "librispeech" and r.kind == "speech"
    }
    unseen_speakers = sorted(
        {r.speaker_id for r in new_records if r.speaker_id not in existing_map}
    )

    if unseen_speakers:
        rng = random.Random(seed)
        rng.shuffle(unseen_speakers)
        n = len(unseen_speakers)
        if not existing_map:
            # Fresh split across all unseen speakers.
            if n <= 1:
                n_val, n_test = 0, 0
            elif n == 2:
                n_val = 1 if val_frac > 0 else 0
                n_test = 0 if n_val else (1 if test_frac > 0 else 0)
            else:
                n_val = int(round(n * val_frac)) if val_frac > 0 else 0
                n_test = int(round(n * test_frac)) if test_frac > 0 else 0
                if val_frac > 0 and n_val == 0:
                    n_val = 1
                if test_frac > 0 and n_test == 0:
                    n_test = 1
                while n_val + n_test >= n:
                    if n_val >= n_test and n_val > 0:
                        n_val -= 1
                    elif n_test > 0:
                        n_test -= 1
        else:
            # Incremental resume: only allocate val/test proportionally if desired.
            n_val = int(round(n * val_frac)) if val_frac > 0 else 0
            n_test = int(round(n * test_frac)) if test_frac > 0 else 0
            while n_val + n_test > n:
                if n_val >= n_test and n_val > 0:
                    n_val -= 1
                elif n_test > 0:
                    n_test -= 1

        test_set = set(unseen_speakers[:n_test])
        val_set = set(unseen_speakers[n_test : n_test + n_val])
        for spk in unseen_speakers:
            if spk in test_set:
                existing_map[spk] = "test"
            elif spk in val_set:
                existing_map[spk] = "val"
            else:
                existing_map[spk] = "train"

    reassigned = [
        StemRecord(**{**asdict(r), "split": existing_map[r.speaker_id]})
        for r in new_records
    ]
    return existing + reassigned


def ingest_librispeech(
    root_dir: str | Path,
    out_dir: str | Path,
    *,
    subsets: list[str] | None = None,
    manifest_path: str | Path | None = None,
    target_sr: int = TARGET_SR,
    target_dbfs: float = TARGET_DBFS,
    min_duration_sec: float = 1.5,
    max_shard_mb: int = 200,
    max_files: int | None = None,
    val_frac: float = 0.0,
    test_frac: float = 0.0,
    seed: int = 42,
) -> Path:
    """Convert LibriSpeech subsets into `.tar` shards + JSONL manifest.

    Uses `soundfile` for decoding (avoids torchaudio's torchcodec requirement).
    Preserves official `dev-*`/`test-*` splits when present. If `val_frac` or
    `test_frac` > 0 and only `train-*` subsets are ingested, applies strict
    speaker-disjoint splitting while preserving assignments across resumes.
    """
    root = Path(root_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m_path = Path(manifest_path) if manifest_path else out / "manifest.jsonl"

    subset_names = subsets or [
        d.name for d in sorted(root.iterdir()) if d.is_dir() and d.name in DEFAULT_SPLIT_MAP
    ]
    if not subset_names:
        raise ValueError(
            f"No LibriSpeech subsets found under {root}. "
            f"Expected folders such as: {sorted(DEFAULT_SPLIT_MAP)}"
        )

    existing = read_manifest(m_path)
    seen_ids = {r.utt_id for r in existing}
    writers: dict[str, ShardWriter] = {}
    new_records: list[StemRecord] = []
    skipped = 0
    rejected = 0
    max_shard_bytes = max_shard_mb * 1024 * 1024
    processed = 0

    try:
        for subset in subset_names:
            subset_dir = root / subset
            if not subset_dir.is_dir():
                raise FileNotFoundError(f"Subset directory not found: {subset_dir}")
            split = DEFAULT_SPLIT_MAP.get(subset, "train")
            prefix = f"speech-{split}"
            if prefix not in writers:
                writers[prefix] = ShardWriter(
                    out,
                    prefix,
                    max_shard_bytes=max_shard_bytes,
                    start_index=next_shard_index(out, prefix),
                )
            writer = writers[prefix]

            print(f"[librispeech] Scanning {subset} ({split})...")
            files = _iter_audio_files(subset_dir)
            if max_files is not None:
                remaining = max(0, max_files - processed)
                files = files[:remaining]
            print(f"[librispeech] {subset} ({split}): {len(files)} audio file(s)")

            with progress(files, desc=f"LibriSpeech {subset}", unit="file", leave=True) as bar:
                for idx, audio_path in enumerate(bar, 1):
                    utt_id = f"librispeech_{audio_path.stem}"
                    if utt_id in seen_ids:
                        skipped += 1
                    else:
                        # Standard layout: <subset>/<speaker_id>/<chapter_id>/<utt>.flac
                        rel_parts = audio_path.relative_to(subset_dir).parts
                        if len(rel_parts) < 2:
                            raise ValueError(
                                f"Unexpected LibriSpeech layout for {audio_path}: "
                                f"expected <subset>/<speaker_id>/.../<utt>.flac"
                            )
                        speaker_id = f"librispeech:{rel_parts[0]}"

                        raw_audio, orig_sr = sf.read(audio_path, dtype="float32", always_2d=True)
                        try:
                            stem, rms_dbfs = prepare_stem(
                                raw_audio,
                                orig_sr,
                                target_sr=target_sr,
                                target_dbfs=target_dbfs,
                                trim=True,
                                min_duration_sec=min_duration_sec,
                                channels_first=False,
                            )
                        except ValueError:
                            rejected += 1
                        else:
                            rec = writer.add_stem(
                                utt_id=utt_id,
                                audio=stem,
                                source="librispeech",
                                speaker_id=speaker_id,
                                split=split,
                                rms_dbfs=rms_dbfs,
                                sample_rate=target_sr,
                                kind="speech",
                                purity_verified=True,
                                metadata={"subset": subset},
                            )
                            new_records.append(rec)
                            seen_ids.add(utt_id)
                            processed += 1

                    if idx % 200 == 0 or idx == len(files):
                        bar.set_postfix(
                            packed=len(new_records), skipped=skipped, rejected=rejected
                        )

            if max_files is not None and processed >= max_files:
                break
    finally:
        for w in writers.values():
            w.close()

    train_only = all(s.startswith("train-") for s in subset_names)
    if (val_frac > 0.0 or test_frac > 0.0) and train_only:
        combined = _assign_preserving_existing(
            existing,
            new_records,
            val_frac=val_frac,
            test_frac=test_frac,
            seed=seed,
        )
    else:
        combined = existing + new_records

    validate_manifest(combined, check_speaker_disjoint=True)
    write_manifest(combined, m_path)
    print(
        f"[librispeech] Packed {len(new_records)} new stem(s) "
        f"(skipped={skipped}, rejected={rejected}) -> {m_path}"
    )
    print(format_manifest_stats(combined))
    return m_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack LibriSpeech into 8 kHz .tar shards")
    parser.add_argument("--root", required=True, help="Path to extracted LibriSpeech directory")
    parser.add_argument("--out", required=True, help="Output shard directory")
    parser.add_argument(
        "--subsets", nargs="*", default=None, help="Subset folders (e.g. train-clean-100 dev-clean)"
    )
    parser.add_argument("--manifest", default=None, help="Manifest JSONL path (default: <out>/manifest.jsonl)")
    parser.add_argument("--sr", type=int, default=TARGET_SR, help="Target sample rate (default: 8000)")
    parser.add_argument("--min-duration", type=float, default=1.5, help="Minimum stem duration in seconds")
    parser.add_argument("--max-shard-mb", type=int, default=200, help="Max shard size in MB")
    parser.add_argument("--max-files", type=int, default=None, help="Optional cap for quick dry-runs")
    parser.add_argument("--val-frac", type=float, default=0.0, help="Speaker-disjoint val fraction when train-only")
    parser.add_argument("--test-frac", type=float, default=0.0, help="Speaker-disjoint test fraction when train-only")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for speaker splitting")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ingest_librispeech(
        root_dir=args.root,
        out_dir=args.out,
        subsets=args.subsets,
        manifest_path=args.manifest,
        target_sr=args.sr,
        min_duration_sec=args.min_duration,
        max_shard_mb=args.max_shard_mb,
        max_files=args.max_files,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
