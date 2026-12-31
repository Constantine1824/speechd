"""Unified JSONL manifest schema, validation, and speaker-disjoint splitting."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_SPLITS = {"train", "val", "test"}
VALID_KINDS = {"speech", "noise"}


@dataclass
class StemRecord:
    """Metadata record for a single audio stem stored inside a `.tar` shard."""

    utt_id: str
    source: str
    speaker_id: str
    split: str
    sample_rate: int
    duration_sec: float
    rms_dbfs: float
    shard: str
    member: str
    kind: str = "speech"
    purity_verified: bool = True
    video_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.utt_id or not self.utt_id.strip():
            raise ValueError("utt_id must be non-empty")
        if not self.source or not self.source.strip():
            raise ValueError(f"{self.utt_id}: source must be non-empty")
        if not self.speaker_id or not self.speaker_id.strip():
            raise ValueError(f"{self.utt_id}: speaker_id must be non-empty")
        if self.split not in VALID_SPLITS:
            raise ValueError(
                f"{self.utt_id}: split must be one of {sorted(VALID_SPLITS)}, got {self.split!r}"
            )
        if self.kind not in VALID_KINDS:
            raise ValueError(
                f"{self.utt_id}: kind must be one of {sorted(VALID_KINDS)}, got {self.kind!r}"
            )
        if self.sample_rate <= 0:
            raise ValueError(f"{self.utt_id}: sample_rate must be positive")
        if not math.isfinite(self.duration_sec) or self.duration_sec <= 0:
            raise ValueError(f"{self.utt_id}: duration_sec must be finite and positive")
        if not math.isfinite(self.rms_dbfs):
            raise ValueError(f"{self.utt_id}: rms_dbfs must be finite")
        if not self.shard or not self.member:
            raise ValueError(f"{self.utt_id}: shard and member must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data["metadata"]:
            data.pop("metadata", None)
        if data["video_id"] is None:
            data.pop("video_id", None)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StemRecord:
        record = cls(
            utt_id=raw["utt_id"],
            source=raw["source"],
            speaker_id=raw["speaker_id"],
            split=raw["split"],
            sample_rate=int(raw["sample_rate"]),
            duration_sec=float(raw["duration_sec"]),
            rms_dbfs=float(raw["rms_dbfs"]),
            shard=raw["shard"],
            member=raw["member"],
            kind=raw.get("kind", "speech"),
            purity_verified=bool(raw.get("purity_verified", True)),
            video_id=raw.get("video_id"),
            metadata=dict(raw.get("metadata") or {}),
        )
        record.validate()
        return record


def write_manifest(
    records: Iterable[StemRecord],
    path: str | Path,
    *,
    append: bool = False,
) -> int:
    """Write StemRecord entries as UTF-8 JSONL. Returns number of records written.

    When `append=False`, writes to a temp file in the destination directory,
    fsyncs, and replaces atomically so a mid-write crash cannot truncate an
    existing manifest.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    if append:
        with dest.open("a", encoding="utf-8") as fh:
            for rec in records:
                rec.validate()
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            fh.flush()
            os.fsync(fh.fileno())
        return count

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in records:
                rec.validate()
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return count


def read_manifest(path: str | Path) -> list[StemRecord]:
    """Load and validate StemRecord entries from a JSONL manifest."""
    src = Path(path)
    if not src.exists():
        return []
    records: list[StemRecord] = []
    with src.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{src}:{line_no}: invalid JSON: {exc}") from exc
            records.append(StemRecord.from_dict(raw))
    return records


def validate_manifest(
    records: Iterable[StemRecord],
    *,
    check_speaker_disjoint: bool = True,
) -> None:
    """Verify record integrity, unique IDs, and optional speaker-disjoint splits."""
    seen_ids: set[str] = set()
    speakers_by_kind_split: dict[tuple[str, str], set[str]] = defaultdict(set)

    for rec in records:
        rec.validate()
        if rec.utt_id in seen_ids:
            raise ValueError(f"Duplicate utt_id in manifest: {rec.utt_id}")
        seen_ids.add(rec.utt_id)
        speakers_by_kind_split[(rec.kind, rec.split)].add(rec.speaker_id)

    if check_speaker_disjoint:
        for kind in VALID_KINDS:
            splits_present = [s for s in ("train", "val", "test") if (kind, s) in speakers_by_kind_split]
            for i, s1 in enumerate(splits_present):
                for s2 in splits_present[i + 1 :]:
                    overlap = speakers_by_kind_split[(kind, s1)] & speakers_by_kind_split[(kind, s2)]
                    if overlap:
                        sample = sorted(overlap)[:5]
                        raise ValueError(
                            f"Speaker/group leakage detected for kind={kind!r} between "
                            f"{s1!r} and {s2!r}: {sample}"
                        )


def assign_speaker_splits(
    records: list[StemRecord],
    *,
    val_frac: float = 0.05,
    test_frac: float = 0.05,
    seed: int = 42,
) -> list[StemRecord]:
    """Assign train/val/test splits strictly grouped by `(kind, speaker_id)`.

    Guarantees no speaker (or noise recording group) ever crosses splits when
    there are at least 3 distinct groups. For 1–2 groups, puts all into `train`
    (1 group) or splits `train`/`val` (2 groups) to avoid empty training sets.
    """
    if not (0.0 <= val_frac < 1.0 and 0.0 <= test_frac < 1.0 and val_frac + test_frac < 1.0):
        raise ValueError("val_frac and test_frac must be in [0, 1) and sum to < 1")

    groups_by_kind: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        groups_by_kind[rec.kind].add(rec.speaker_id)

    rng = random.Random(seed)
    split_map: dict[tuple[str, str], str] = {}

    for kind, groups in sorted(groups_by_kind.items()):
        ordered = sorted(groups)
        rng.shuffle(ordered)
        n = len(ordered)

        if n <= 1:
            n_val = 0
            n_test = 0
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
            # Always keep at least one group for train.
            while n_val + n_test >= n:
                if n_val >= n_test and n_val > 0:
                    n_val -= 1
                elif n_test > 0:
                    n_test -= 1

        test_groups = set(ordered[:n_test])
        val_groups = set(ordered[n_test : n_test + n_val])
        for grp in ordered:
            if grp in test_groups:
                split_map[(kind, grp)] = "test"
            elif grp in val_groups:
                split_map[(kind, grp)] = "val"
            else:
                split_map[(kind, grp)] = "train"

    assigned: list[StemRecord] = []
    for rec in records:
        new_rec = StemRecord(**{**asdict(rec), "split": split_map[(rec.kind, rec.speaker_id)]})
        assigned.append(new_rec)

    validate_manifest(assigned, check_speaker_disjoint=True)
    return assigned


def manifest_stats(records: Iterable[StemRecord]) -> dict[str, Any]:
    """Compute summary statistics grouped by (kind, split)."""
    counts: Counter[tuple[str, str]] = Counter()
    durations: defaultdict[tuple[str, str], float] = defaultdict(float)
    speakers: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    sources: Counter[str] = Counter()

    for rec in records:
        key = (rec.kind, rec.split)
        counts[key] += 1
        durations[key] += rec.duration_sec
        speakers[key].add(rec.speaker_id)
        sources[rec.source] += 1

    groups = {}
    for key in sorted(counts):
        kind, split = key
        groups[f"{kind}:{split}"] = {
            "utterances": counts[key],
            "speakers": len(speakers[key]),
            "hours": round(durations[key] / 3600.0, 3),
        }

    return {
        "total_utterances": sum(counts.values()),
        "total_hours": round(sum(durations.values()) / 3600.0, 3),
        "sources": dict(sorted(sources.items())),
        "groups": groups,
    }


def format_manifest_stats(records: Iterable[StemRecord]) -> str:
    """Return a human-readable summary table of a manifest."""
    stats = manifest_stats(records)
    lines = [
        f"Total: {stats['total_utterances']} clips, {stats['total_hours']:.2f} h",
        f"Sources: {stats['sources']}",
    ]
    for name, info in stats["groups"].items():
        lines.append(
            f"  {name:14s} | {info['utterances']:6d} clips | "
            f"{info['speakers']:4d} groups | {info['hours']:6.2f} h"
        )
    return "\n".join(lines)
