"""Two-step YouTube podcast discovery & ingestion (`discover` and `ingest`).

Workflow
--------
1. `discover`: searches YouTube via `yt-dlp` (metadata only, no downloads),
   uses YouTube's native Creative Commons search filter (`sp=EgIwAQ%3D%3D`) by
   default, enforces **10–90 min (1h30m max)**, blocklist keywords, language
   match, and manifest/ledger deduplication, then writes a reviewable YAML.
2. `ingest`: downloads audio-only for curated/reviewed YAML sources into a temp
   directory with `tqdm` progress bars, converts to 8 kHz mono `int16`, checks
   speech ratio via `silero-vad`, optionally filters/clusters single-speaker
   purity on 16 kHz audio via ECAPA-TDNN, flushes each `.tar` shard BEFORE
   appending to `manifest.jsonl`, persists all seen `video_id`s (including
   `role="eval"` and rejected episodes) in `youtube_seen.jsonl`, and deletes
   each raw WAV immediately after processing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
import urllib.parse
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from data.audio_utils import TARGET_DBFS, TARGET_SR, prepare_stem, resample_audio, to_mono
from data.download import progress
from data.manifest import write_manifest
from data.shard_packer import ShardWriter, existing_video_ids, next_shard_index

DEFAULT_BLOCKLIST = [
    "music",
    "lofi",
    "asmr",
    "soundtrack",
    "gameplay",
    "reaction",
    "shorts",
]

YOUTUBE_CC_SEARCH_SP = "EgIwAQ=="


@dataclass
class FilterDefaults:
    min_duration_min: float = 10.0
    max_duration_min: float = 90.0  # 1h30m hard cap
    creative_commons_only: bool = True
    min_speech_ratio: float = 0.60
    language: str | None = "en"
    blocklist_keywords: list[str] = field(default_factory=lambda: list(DEFAULT_BLOCKLIST))


@dataclass
class SourceEntry:
    url: str
    role: str = "stems"  # "stems" | "eval" | "both"
    speaker_mode: str = "solo"  # "solo" | "multi"
    declared_speakers: int | None = None
    language: str | None = None
    max_episodes: int = 3
    video_id: str | None = None
    title: str | None = None
    license: str | None = None
    duration_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "url": self.url,
            "role": self.role,
            "speaker_mode": self.speaker_mode,
        }
        if self.declared_speakers is not None:
            data["declared_speakers"] = self.declared_speakers
        if self.language is not None:
            data["language"] = self.language
        if self.max_episodes != 3:
            data["max_episodes"] = self.max_episodes
        for opt in ("video_id", "title", "license", "duration_sec"):
            val = getattr(self, opt)
            if val is not None:
                data[opt] = val
        return data


class _YtdlpErrorLogger:
    """Capture `yt-dlp` error lines even when playlist `ignoreerrors` is enabled."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def debug(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass

    def error(self, msg: str) -> None:
        self.errors.append(str(msg))


def _load_seen_ledger(ledger_path: Path) -> set[str]:
    if not ledger_path.is_file():
        return set()
    ids: set[str] = set()
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                vid = obj.get("video_id")
                if vid:
                    ids.add(str(vid))
            except json.JSONDecodeError:
                continue
    return ids


def _append_seen_ledger(ledger_path: Path, video_id: str, status: str, reason: str | None = None) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"video_id": video_id, "status": status}
    if reason:
        record["reason"] = reason
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load_sources_yaml(path: str | Path) -> tuple[FilterDefaults, list[SourceEntry]]:
    """Parse a `youtube_sources.yaml` file into `(FilterDefaults, list[SourceEntry])`."""
    src = Path(path)
    raw = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{src}: expected top-level YAML mapping")

    d_raw = raw.get("defaults") or {}
    defaults = FilterDefaults(
        min_duration_min=float(d_raw.get("min_duration_min", 10.0)),
        max_duration_min=float(d_raw.get("max_duration_min", 90.0)),
        creative_commons_only=bool(d_raw.get("creative_commons_only", True)),
        min_speech_ratio=float(d_raw.get("min_speech_ratio", 0.60)),
        language=d_raw.get("language", "en"),
        blocklist_keywords=[str(k).lower() for k in d_raw.get("blocklist_keywords", DEFAULT_BLOCKLIST)],
    )

    entries: list[SourceEntry] = []
    for item in raw.get("sources") or []:
        role = str(item.get("role", "stems"))
        if role not in {"stems", "eval", "both"}:
            raise ValueError(f"Invalid role {role!r}; expected stems, eval, or both")
        speaker_mode = str(item.get("speaker_mode", "solo"))
        if speaker_mode not in {"solo", "multi"}:
            raise ValueError(f"Invalid speaker_mode {speaker_mode!r}; expected solo or multi")
        declared = item.get("declared_speakers")
        entries.append(
            SourceEntry(
                url=str(item["url"]),
                role=role,
                speaker_mode=speaker_mode,
                declared_speakers=int(declared) if declared is not None else None,
                language=item.get("language", defaults.language),
                max_episodes=int(item.get("max_episodes", 3)),
                video_id=item.get("video_id"),
                title=item.get("title"),
                license=item.get("license"),
                duration_sec=float(item["duration_sec"]) if item.get("duration_sec") is not None else None,
            )
        )
    return defaults, entries


def is_creative_commons(license_str: str | None) -> bool:
    """Return True if metadata license string clearly indicates Creative Commons."""
    if not license_str:
        return False
    lowered = license_str.strip().lower()
    return "creative commons" in lowered or lowered.startswith("cc by") or "cc-by" in lowered


def hint_speaker_count(title: str = "", description: str = "") -> int | None:
    """Weak regex hint for episode speaker count (metadata only, never ground truth)."""
    text = f"{title} {description}".lower()
    if re.search(r"\b(solo episode|solo podcast|monologue)\b", text):
        return 1
    if re.search(r"\b(3[- ]person|three[- ]person|panel of 3)\b", text):
        return 3
    if re.search(r"\b(2[- ]person|two[- ]person)\b|(?<!\w)(with|feat\.|ft\.|w/)(?=\s|$)", text):
        return 2
    return None


def filter_metadata(
    meta: dict[str, Any],
    defaults: FilterDefaults,
    *,
    seen_ids: set[str] | None = None,
    allow_non_cc: bool = False,
    strict_language: bool = False,
) -> tuple[bool, str | None]:
    """Apply pre-download metadata filters to a single `yt-dlp` info dict."""
    video_id = meta.get("id")
    if not video_id:
        return False, "missing video_id"
    if seen_ids and video_id in seen_ids:
        return False, "duplicate video_id"

    if meta.get("is_live") or meta.get("live_status") == "is_live":
        return False, "livestream"

    duration = meta.get("duration")
    if duration is None:
        return False, "missing duration"
    duration = float(duration)
    min_sec = defaults.min_duration_min * 60.0
    max_sec = defaults.max_duration_min * 60.0
    if duration < min_sec:
        return False, f"too short ({duration / 60:.1f}m < {defaults.min_duration_min:.0f}m)"
    if duration > max_sec:
        return False, f"too long ({duration / 60:.1f}m > {defaults.max_duration_min:.0f}m)"

    if defaults.creative_commons_only and not allow_non_cc:
        if not is_creative_commons(meta.get("license")):
            return False, f"non-CC or missing license ({meta.get('license')!r})"

    haystack = f"{meta.get('title', '')} {meta.get('description', '')}".lower()
    for kw in defaults.blocklist_keywords:
        if kw and kw.lower() in haystack:
            return False, f"blocked keyword {kw!r}"

    if defaults.language:
        lang = meta.get("language")
        if lang is None:
            if strict_language:
                return False, "missing language metadata"
        elif not str(lang).lower().startswith(defaults.language.lower()):
            return False, f"language mismatch ({lang!r} != {defaults.language!r})"

    return True, None


def dedup_video_ids(entries: list[SourceEntry], seen_ids: set[str]) -> list[SourceEntry]:
    """Drop entries whose video_id is already in `seen_ids` or duplicated in `entries`."""
    out: list[SourceEntry] = []
    local_seen = set(seen_ids)
    for entry in entries:
        if entry.video_id and entry.video_id in local_seen:
            continue
        if entry.video_id:
            local_seen.add(entry.video_id)
        out.append(entry)
    return out


def _import_ytdlp():
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            'yt-dlp is required for YouTube discovery/ingestion. Install with: pip install ".[data]"'
        ) from exc
    return yt_dlp


def _is_bot_challenge(message: str) -> bool:
    """Detect anti-bot / sign-in / CAPTCHA blocks so ingestion stops cleanly."""
    lowered = message.lower()
    return any(
        token in lowered
        for token in ("sign in to confirm", "captcha", "not a bot", "confirm your age")
    )


def _is_rate_limit_error(message: str) -> bool:
    """Detect transient HTTP 429 / throttling responses."""
    lowered = message.lower()
    return "429" in lowered or "too many requests" in lowered or "rate limit" in lowered


def _extract_with_backoff(
    ydl_opts: dict[str, Any],
    target: str,
    *,
    download: bool,
    max_retries: int = 3,
    backoff_sec: float = 10.0,
) -> Any:
    """Call `yt_dlp.YoutubeDL.extract_info` with polite backoff on HTTP 429.

    Never attempts to bypass CAPTCHAs or bot challenges: raises immediately so
    the caller can flush progress and stop cleanly. Captures logged errors too so
    `ignoreerrors` never hides 429 or bot-check failures.
    """
    yt_dlp = _import_ytdlp()
    for attempt in range(max_retries + 1):
        logger = _YtdlpErrorLogger()
        opts = {**ydl_opts, "logger": logger}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(target, download=download)
        except Exception as exc:
            msg = str(exc)
            if _is_bot_challenge(msg):
                raise RuntimeError(
                    "YouTube returned a bot/sign-in challenge. Stopping cleanly — "
                    "wait, run from a non-datacenter network, or pass sanctioned "
                    "--cookies <cookies.txt>. Original error: " + msg
                ) from exc
            if _is_rate_limit_error(msg) and attempt < max_retries:
                wait = backoff_sec * (2**attempt)
                print(
                    f"[youtube] Rate limited (HTTP 429), sleeping {wait:.0f}s "
                    f"before retry {attempt + 1}/{max_retries}..."
                )
                time.sleep(wait)
                continue
            raise

        # Even when ignoreerrors=True (for playlists), surface bot/429 errors caught by logger.
        bot_errs = [e for e in logger.errors if _is_bot_challenge(e)]
        if bot_errs:
            raise RuntimeError(
                "YouTube returned a bot/sign-in challenge. Stopping cleanly — "
                "wait, run from a non-datacenter network, or pass sanctioned "
                "--cookies <cookies.txt>. Original error: " + bot_errs[0]
            )
        rate_errs = [e for e in logger.errors if _is_rate_limit_error(e)]
        if rate_errs and info is None:
            if attempt < max_retries:
                wait = backoff_sec * (2**attempt)
                print(
                    f"[youtube] Rate limited (HTTP 429), sleeping {wait:.0f}s "
                    f"before retry {attempt + 1}/{max_retries}..."
                )
                time.sleep(wait)
                continue
            raise RuntimeError(f"YouTube rate-limited after {max_retries} retries: {rate_errs[0]}")
        return info

    raise RuntimeError(f"Exhausted retries for {target}")


def build_search_target(query: str, *, max_results: int = 20, cc_only: bool = True) -> str:
    """Build a `yt-dlp` search target.

    When `cc_only=True`, uses YouTube's native Creative Commons search filter
    (`sp=EgIwAQ%3D%3D`) so metadata requests aren't wasted on non-CC results.
    The post-fetch `is_creative_commons` check remains active as a safety net.
    """
    if not cc_only:
        return f"ytsearch{max_results}:{query}"
    params = urllib.parse.urlencode({"search_query": query, "sp": YOUTUBE_CC_SEARCH_SP})
    return f"https://www.youtube.com/results?{params}"


def discover_candidates(
    query: str,
    defaults: FilterDefaults,
    *,
    max_results: int = 20,
    role: str = "stems",
    speaker_mode: str = "solo",
    manifest_path: str | Path | None = None,
    seen_ledger_path: str | Path | None = None,
    allow_non_cc: bool = False,
    strict_language: bool = False,
    sleep_requests: float = 1.5,
    cookies_file: str | Path | None = None,
    max_retries: int = 3,
) -> list[SourceEntry]:
    """Search YouTube metadata via `yt-dlp` and return filtered candidate entries."""
    seen_ids = existing_video_ids(manifest_path) if manifest_path else set()
    if seen_ledger_path:
        seen_ids |= _load_seen_ledger(Path(seen_ledger_path))
    use_cc_filter = defaults.creative_commons_only and not allow_non_cc

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignoreerrors": True,
        "extract_flat": False,
        "sleep_interval_requests": sleep_requests,
        "retries": max_retries,
    }
    if use_cc_filter:
        ydl_opts["playlistend"] = max_results
    if cookies_file:
        ydl_opts["cookiefile"] = str(cookies_file)

    search_spec = build_search_target(query, max_results=max_results, cc_only=use_cc_filter)
    candidates: list[SourceEntry] = []
    rejected_reasons: dict[str, int] = {}

    info = _extract_with_backoff(
        ydl_opts, search_spec, download=False, max_retries=max_retries
    )
    entries = (info or {}).get("entries") or []
    for item in progress(entries, desc=f"Filtering '{query[:24]}'", unit="vid"):
        if not item:
            continue
        ok, reason = filter_metadata(
            item,
            defaults,
            seen_ids=seen_ids,
            allow_non_cc=allow_non_cc,
            strict_language=strict_language,
        )
        if not ok:
            key = reason or "unknown"
            rejected_reasons[key] = rejected_reasons.get(key, 0) + 1
            continue

        vid = item["id"]
        url = item.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}"
        hint = hint_speaker_count(item.get("title", ""), item.get("description", ""))
        candidates.append(
            SourceEntry(
                url=url,
                role=role,
                speaker_mode=speaker_mode,
                declared_speakers=hint,
                language=item.get("language"),
                max_episodes=1,
                video_id=vid,
                title=item.get("title"),
                license=item.get("license"),
                duration_sec=float(item["duration"]) if item.get("duration") is not None else None,
            )
        )
        seen_ids.add(vid)

    print(f"[youtube] discover kept {len(candidates)} candidate(s) for query={query!r}")
    if rejected_reasons:
        top = sorted(rejected_reasons.items(), key=lambda kv: -kv[1])[:5]
        print(f"[youtube] top rejections: {top}")
    return candidates


def save_candidates_yaml(
    candidates: list[SourceEntry],
    defaults: FilterDefaults,
    out_path: str | Path,
) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "defaults": {
            "min_duration_min": defaults.min_duration_min,
            "max_duration_min": defaults.max_duration_min,
            "creative_commons_only": defaults.creative_commons_only,
            "min_speech_ratio": defaults.min_speech_ratio,
            "language": defaults.language,
            "blocklist_keywords": defaults.blocklist_keywords,
        },
        "sources": [c.to_dict() for c in candidates],
    }
    dest.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return dest


def _filter_solo_purity(segments_16k: list[np.ndarray], sample_rate: int, device: str) -> list[bool]:
    """Keep segments whose 16 kHz ECAPA embedding aligns closely with the episode centroid."""
    from speechsep.pipeline.embed import extract_embedding

    if len(segments_16k) < 2:
        return [True] * len(segments_16k)
    embs = np.stack(
        [
            extract_embedding(seg, sample_rate, device=device)
            for seg in progress(segments_16k, desc="ECAPA solo purity", unit="turn", leave=False)
        ]
    )
    centroid = embs.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid = centroid / norm
    sims = embs @ centroid
    thresh = max(0.45, float(np.median(sims)) - 0.15)
    return [bool(s >= thresh) for s in sims]


def _cluster_multi_turns(
    segments_16k: list[np.ndarray],
    sample_rate: int,
    num_speakers: int | None,
    device: str,
) -> tuple[list[int], bool]:
    """Assign speaker cluster IDs on 16 kHz turns via ECAPA-TDNN + spectral clustering."""
    from speechsep.pipeline.cluster import cluster_speakers
    from speechsep.pipeline.embed import extract_embedding
    from speechsep.schemas import Segment

    if len(segments_16k) < 2:
        return [0] * len(segments_16k), False
    embs = [
        extract_embedding(seg, sample_rate, device=device)
        for seg in progress(segments_16k, desc="ECAPA clustering", unit="turn", leave=False)
    ]
    dummy_segs = [Segment(start=float(i), end=float(i) + 1.0, audio=seg) for i, seg in enumerate(segments_16k)]
    # Clamp fixed k to available segments so cluster_speakers never raises ValueError.
    k = num_speakers if (num_speakers and 2 <= num_speakers <= len(segments_16k)) else None
    labeled = cluster_speakers(embs, dummy_segs, num_speakers=k)
    by_idx = {int(ls.start): ls.speaker_id for ls in labeled}
    return [by_idx[i] for i in range(len(segments_16k))], True


def _make_ytdlp_progress_hook():
    """Create a `(hook, close)` pair for `yt-dlp` backed by `tqdm.auto`."""
    state: dict[str, Any] = {"bar": None}

    def close() -> None:
        bar = state["bar"]
        if bar is not None:
            bar.close()
            state["bar"] = None

    def hook(d: dict[str, Any]) -> None:
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            done = int(d.get("downloaded_bytes") or 0)
            bar = state["bar"]
            if bar is None:
                name = Path(d.get("filename") or "audio").name[:32]
                bar = progress(
                    total=total if total and total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"DL {name}",
                    leave=False,
                )
                state["bar"] = bar
            elif total and total > 0 and bar.total != total:
                bar.total = total
            if done < bar.n:
                bar.reset(total=bar.total)
            delta = done - bar.n
            if delta > 0:
                bar.update(delta)
        elif status in {"finished", "error"}:
            close()

    return hook, close


def ingest_sources(
    config_path: str | Path,
    out_dir: str | Path,
    *,
    manifest_path: str | Path | None = None,
    eval_dir: str | Path | None = None,
    seen_ledger_path: str | Path | None = None,
    target_sr: int = TARGET_SR,
    target_dbfs: float = TARGET_DBFS,
    min_turn_sec: float = 2.0,
    max_turn_sec: float = 15.0,
    eval_clip_sec: float = 30.0,
    max_eval_clips_per_video: int = 4,
    max_shard_mb: int = 200,
    purity_check: bool = False,
    device: str = "cpu",
    allow_non_cc: bool = False,
    sleep_interval: float = 3.0,
    max_sleep_interval: float = 8.0,
    sleep_requests: float = 1.5,
    cookies_file: str | Path | None = None,
    max_retries: int = 3,
) -> Path:
    """Download audio-only YouTube sources into temp storage, filter, and pack shards.

    Flushes and closes the active `.tar` shard BEFORE appending each video's
    records to `manifest.jsonl`, persists all visited `video_id`s in a sidecar
    ledger (`youtube_seen.jsonl`), and deletes raw WAV files immediately after
    processing each video.
    """
    _import_ytdlp()
    from speechsep.pipeline.vad import SILERO_SR, detect_speech
    from speechsep.schemas import NonTranscribableAudioError

    defaults, sources = load_sources_yaml(config_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m_path = Path(manifest_path) if manifest_path else out / "manifest.jsonl"
    eval_root = Path(eval_dir) if eval_dir else out / "eval_clips"
    ledger_path = Path(seen_ledger_path) if seen_ledger_path else out / "youtube_seen.jsonl"

    seen_ids = existing_video_ids(m_path) | _load_seen_ledger(ledger_path)
    prefix = "speech-train"
    total_new = 0

    with ShardWriter(
        out,
        prefix,
        max_shard_bytes=max_shard_mb * 1024 * 1024,
        start_index=next_shard_index(out, prefix),
    ) as writer:
        for entry in progress(sources, desc="YouTube sources", unit="src"):
            if entry.video_id and entry.video_id in seen_ids:
                print(f"[youtube] Already processed {entry.video_id}, skipping")
                continue

            entry_defaults = replace(defaults, language=entry.language) if entry.language else defaults
            ytdlp_hook, close_ytdlp_bar = _make_ytdlp_progress_hook()
            ydl_opts: dict[str, Any] = {
                "quiet": True,
                "no_warnings": True,
                "format": "bestaudio/best",
                "ignoreerrors": True,  # logger hook inside _extract_with_backoff still catches 429/bot checks
                "playlistend": entry.max_episodes,
                "sleep_interval": sleep_interval,
                "max_sleep_interval": max_sleep_interval,
                "sleep_interval_requests": sleep_requests,
                "retries": max_retries,
                "progress_hooks": [ytdlp_hook],
                "postprocessors": [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "wav",
                        "preferredquality": "0",
                    }
                ],
            }
            if cookies_file:
                ydl_opts["cookiefile"] = str(cookies_file)

            with tempfile.TemporaryDirectory(prefix="speechsep_yt_") as tmp:
                ydl_opts["outtmpl"] = str(Path(tmp) / "%(id)s.%(ext)s")
                try:
                    info = _extract_with_backoff(
                        ydl_opts, entry.url, download=True, max_retries=max_retries
                    )
                except RuntimeError as exc:
                    print(f"[youtube] Stopping ingestion cleanly: {exc}")
                    break
                finally:
                    close_ytdlp_bar()
                items = (info or {}).get("entries") if info and "entries" in info else [info]
                items_list = list(items or [])
                item_iter = (
                    progress(items_list, desc="Playlist items", unit="vid", leave=False)
                    if len(items_list) > 1
                    else items_list
                )

                for meta in item_iter:
                    if not meta:
                        continue
                    vid = meta.get("id", "unknown")
                    wav_path = Path(tmp) / f"{vid}.wav"
                    try:
                        ok, reason = filter_metadata(
                            meta,
                            entry_defaults,
                            seen_ids=seen_ids,
                            allow_non_cc=allow_non_cc,
                        )
                        if not ok:
                            print(f"[youtube] Skipping {vid}: {reason}")
                            if vid != "unknown" and reason != "duplicate video_id":
                                _append_seen_ledger(ledger_path, vid, "skipped", reason)
                                seen_ids.add(vid)
                            continue

                        if not wav_path.is_file():
                            print(f"[youtube] Missing extracted WAV for {vid}, skipping")
                            continue

                        try:
                            raw, sr = sf.read(wav_path, dtype="float32", always_2d=True)
                            mono = to_mono(raw, channels_first=False)
                            audio_16k = resample_audio(mono, sr, SILERO_SR)
                            segments = detect_speech(
                                audio_16k, sample_rate=SILERO_SR, min_speech_duration_ms=500
                            )
                        except (NonTranscribableAudioError, sf.LibsndfileError, ValueError) as exc:
                            print(f"[youtube] Skipping {vid}: audio processing failed ({exc})")
                            _append_seen_ledger(ledger_path, vid, "failed", str(exc))
                            seen_ids.add(vid)
                            continue

                        total_sec = len(audio_16k) / float(SILERO_SR)
                        speech_sec = sum(seg.duration for seg in segments)
                        speech_ratio = speech_sec / total_sec if total_sec > 0 else 0.0

                        if speech_ratio < entry_defaults.min_speech_ratio:
                            msg = f"speech_ratio={speech_ratio:.2f} < {entry_defaults.min_speech_ratio:.2f}"
                            print(f"[youtube] Skipping {vid}: {msg}")
                            _append_seen_ledger(ledger_path, vid, "skipped", msg)
                            seen_ids.add(vid)
                            continue

                        if entry.role in {"eval", "both"}:
                            vid_eval_dir = eval_root / vid
                            vid_eval_dir.mkdir(parents=True, exist_ok=True)
                            audio_target = resample_audio(mono, sr, target_sr)
                            clip_len = int(round(eval_clip_sec * target_sr))
                            meta_records = []
                            for c_idx in range(max_eval_clips_per_video):
                                start = c_idx * clip_len
                                if start + clip_len > len(audio_target):
                                    break
                                clip_path = vid_eval_dir / f"clip_{c_idx:02d}.wav"
                                sf.write(
                                    clip_path,
                                    audio_target[start : start + clip_len],
                                    target_sr,
                                    subtype="PCM_16",
                                )
                                meta_records.append(str(clip_path.name))
                            (vid_eval_dir / "metadata.json").write_text(
                                json.dumps(
                                    {
                                        "video_id": vid,
                                        "title": meta.get("title"),
                                        "channel": meta.get("channel"),
                                        "license": meta.get("license"),
                                        "declared_speakers": entry.declared_speakers,
                                        "speaker_mode": entry.speaker_mode,
                                        "speech_ratio": round(speech_ratio, 3),
                                        "clips": meta_records,
                                    },
                                    indent=2,
                                    ensure_ascii=False,
                                ),
                                encoding="utf-8",
                            )

                        video_records = []
                        if entry.role in {"stems", "both"}:
                            turn_audios_16k: list[np.ndarray] = []
                            turn_audios_out: list[np.ndarray] = []
                            turn_dbfs: list[float] = []
                            for seg in progress(segments, desc=f"Turns {vid[:12]}", unit="seg", leave=False):
                                if not (min_turn_sec <= seg.duration <= max_turn_sec):
                                    continue
                                try:
                                    stem_16k, _ = prepare_stem(
                                        seg.audio,
                                        SILERO_SR,
                                        target_sr=SILERO_SR,
                                        target_dbfs=target_dbfs,
                                        trim=True,
                                        min_duration_sec=min_turn_sec,
                                    )
                                    stem_out, rms_dbfs = prepare_stem(
                                        stem_16k,
                                        SILERO_SR,
                                        target_sr=target_sr,
                                        target_dbfs=target_dbfs,
                                        trim=False,
                                        min_duration_sec=min_turn_sec,
                                    )
                                except ValueError:
                                    continue
                                turn_audios_16k.append(stem_16k)
                                turn_audios_out.append(stem_out)
                                turn_dbfs.append(rms_dbfs)

                            if entry.speaker_mode == "solo":
                                keep = (
                                    _filter_solo_purity(turn_audios_16k, SILERO_SR, device)
                                    if purity_check
                                    else [True] * len(turn_audios_16k)
                                )
                                speaker_labels = [f"yt:{vid}"] * len(turn_audios_out)
                                purity_flag = purity_check
                            else:
                                keep = [True] * len(turn_audios_out)
                                if purity_check and len(turn_audios_16k) >= 2:
                                    spk_ids, purity_flag = _cluster_multi_turns(
                                        turn_audios_16k, SILERO_SR, entry.declared_speakers, device
                                    )
                                    speaker_labels = [f"yt:{vid}:s{sid}" for sid in spk_ids]
                                else:
                                    speaker_labels = [f"yt:{vid}"] * len(turn_audios_out)
                                    purity_flag = False

                            for idx, (stem, rms_dbfs, ok_keep, spk_lbl) in enumerate(
                                zip(turn_audios_out, turn_dbfs, keep, speaker_labels)
                            ):
                                if not ok_keep:
                                    continue
                                utt_id = f"yt_{vid}_{idx:04d}"
                                rec = writer.add_stem(
                                    utt_id=utt_id,
                                    audio=stem,
                                    source="youtube",
                                    speaker_id=spk_lbl,
                                    split="train",
                                    rms_dbfs=rms_dbfs,
                                    sample_rate=target_sr,
                                    kind="speech",
                                    purity_verified=purity_flag,
                                    video_id=vid,
                                    metadata={
                                        "speaker_mode": entry.speaker_mode,
                                        "declared_speakers": entry.declared_speakers,
                                        "license": meta.get("license"),
                                    },
                                )
                                video_records.append(rec)

                            if video_records:
                                # Flush/close active tar BEFORE recording pointers in manifest.jsonl.
                                writer.flush_and_rotate()
                                write_manifest(video_records, m_path, append=True)
                                total_new += len(video_records)
                            print(
                                f"[youtube] {vid}: packed {len(video_records)} stem(s) "
                                f"(purity_verified={purity_flag})"
                            )

                        _append_seen_ledger(ledger_path, vid, f"ingested:{entry.role}")
                        seen_ids.add(vid)
                    finally:
                        wav_path.unlink(missing_ok=True)

    print(f"[youtube] Total new stems packed: {total_new} -> {m_path}")
    return m_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover and ingest YouTube podcasts")
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover", help="Search metadata only and write candidates YAML")
    p_disc.add_argument("--config", required=True, help="Path to youtube_sources.yaml")
    p_disc.add_argument("--query", required=True, help="Search query (e.g. 'solo podcast episode')")
    p_disc.add_argument("--max-results", type=int, default=20, help="Max search results to inspect")
    p_disc.add_argument("--role", default="stems", choices=["stems", "eval", "both"])
    p_disc.add_argument("--speaker-mode", default="solo", choices=["solo", "multi"])
    p_disc.add_argument("--manifest", default=None, help="Existing manifest.jsonl for deduplication")
    p_disc.add_argument("--seen-ledger", default=None, help="Optional youtube_seen.jsonl for deduplication")
    p_disc.add_argument("--out", required=True, help="Output candidates YAML path")
    p_disc.add_argument("--allow-non-cc", action="store_true", help="Disable Creative Commons-only default")
    p_disc.add_argument("--strict-language", action="store_true", help="Reject videos missing language tag")
    p_disc.add_argument("--sleep-requests", type=float, default=1.5, help="Delay between metadata requests (s)")
    p_disc.add_argument("--cookies", default=None, help="Optional Netscape cookies.txt for sanctioned auth")
    p_disc.add_argument("--max-retries", type=int, default=3, help="Retries on transient HTTP 429")

    p_ing = sub.add_parser("ingest", help="Download audio-only sources and pack 8 kHz shards")
    p_ing.add_argument("--config", required=True, help="Curated or reviewed candidates YAML")
    p_ing.add_argument("--out", required=True, help="Output shard directory")
    p_ing.add_argument("--manifest", default=None, help="Manifest JSONL path (default: <out>/manifest.jsonl)")
    p_ing.add_argument("--eval-dir", default=None, help="Directory for role=eval/both clips")
    p_ing.add_argument("--seen-ledger", default=None, help="Sidecar ledger path (default: <out>/youtube_seen.jsonl)")
    p_ing.add_argument("--purity-check", action="store_true", help="Use 16 kHz ECAPA-TDNN purity/clustering filter")
    p_ing.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p_ing.add_argument("--allow-non-cc", action="store_true", help="Allow non-CC curated sources")
    p_ing.add_argument("--max-shard-mb", type=int, default=200)
    p_ing.add_argument("--sleep-interval", type=float, default=3.0, help="Min sleep between downloads (s)")
    p_ing.add_argument("--max-sleep-interval", type=float, default=8.0, help="Max sleep between downloads (s)")
    p_ing.add_argument("--sleep-requests", type=float, default=1.5, help="Delay between metadata requests (s)")
    p_ing.add_argument("--cookies", default=None, help="Optional Netscape cookies.txt for sanctioned auth")
    p_ing.add_argument("--max-retries", type=int, default=3, help="Retries on transient HTTP 429")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "discover":
        defaults, _ = load_sources_yaml(args.config)
        candidates = discover_candidates(
            query=args.query,
            defaults=defaults,
            max_results=args.max_results,
            role=args.role,
            speaker_mode=args.speaker_mode,
            manifest_path=args.manifest,
            seen_ledger_path=args.seen_ledger,
            allow_non_cc=args.allow_non_cc,
            strict_language=args.strict_language,
            sleep_requests=args.sleep_requests,
            cookies_file=args.cookies,
            max_retries=args.max_retries,
        )
        save_candidates_yaml(candidates, defaults, args.out)
        print(f"[youtube] Wrote candidates to: {args.out}")
    else:
        ingest_sources(
            config_path=args.config,
            out_dir=args.out,
            manifest_path=args.manifest,
            eval_dir=args.eval_dir,
            seen_ledger_path=args.seen_ledger,
            purity_check=args.purity_check,
            device=args.device,
            allow_non_cc=args.allow_non_cc,
            max_shard_mb=args.max_shard_mb,
            sleep_interval=args.sleep_interval,
            max_sleep_interval=args.max_sleep_interval,
            sleep_requests=args.sleep_requests,
            cookies_file=args.cookies,
            max_retries=args.max_retries,
        )


if __name__ == "__main__":
    main()
