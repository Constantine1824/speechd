"""Resumable HTTP download helper and shared `tqdm.auto` progress utilities."""

from __future__ import annotations

import http.client
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, TypeVar

T = TypeVar("T")

TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


def progress(iterable: Iterable[T] | None = None, **kwargs: Any) -> Any:
    """Return a `tqdm.auto` progress bar (works cleanly in Colab & CLI).

    Raises `RuntimeError` if `tqdm` is not installed.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError as exc:
        raise RuntimeError(
            'tqdm is required for progress tracking. Install with: pip install ".[data]"'
        ) from exc
    return tqdm(iterable, **kwargs)


def download_file(
    url: str,
    dest: str | Path,
    *,
    chunk_size: int = 1024 * 1024,
    resume: bool = True,
    retries: int = 4,
    backoff_sec: float = 2.0,
    timeout_sec: int = 60,
    desc: str | None = None,
) -> Path:
    """Download `url` to `dest` with HTTP Range resume, retries, and `tqdm` bar.

    Writes to `<dest>.part` first and renames atomically once complete so an
    interrupted download can be safely resumed on the next run. Handles HTTP 416
    (corrupt/oversized `.part`) by restarting cleanly once.
    """
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        print(f"[download] Already exists, skipping: {target}")
        return target

    part = target.with_suffix(target.suffix + ".part")
    label = desc or target.name
    restarted_416 = False
    last_err: Exception | None = None

    for attempt in range(retries + 1):
        downloaded = part.stat().st_size if (resume and part.is_file()) else 0
        headers = {"User-Agent": "speechsep-data/0.1"}
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = getattr(resp, "status", 200)
                if downloaded > 0 and status == 200:
                    # Server ignored Range header; restart cleanly.
                    downloaded = 0
                mode = "ab" if downloaded > 0 else "wb"
                total_header = resp.headers.get("Content-Length")
                total_bytes = (downloaded + int(total_header)) if total_header else None

                with (
                    part.open(mode) as fh,
                    progress(
                        total=total_bytes,
                        initial=downloaded,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=label,
                    ) as bar,
                ):
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        fh.write(buf)
                        downloaded += len(buf)
                        bar.update(len(buf))

            part.replace(target)
            print(f"[download] Saved {target} ({downloaded / (1024 * 1024):.1f} MB)")
            return target

        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 416 and part.is_file() and not restarted_416:
                print(f"[download] HTTP 416 on {part.name}; removing partial file and restarting")
                part.unlink(missing_ok=True)
                restarted_416 = True
                continue
            if exc.code not in TRANSIENT_HTTP_CODES or attempt >= retries:
                raise
            wait = backoff_sec * (2**attempt)
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if retry_after and retry_after.isdigit():
                wait = max(wait, float(retry_after))
            print(f"[download] HTTP {exc.code}, retrying in {wait:.1f}s (attempt {attempt + 1}/{retries})")
            time.sleep(wait)

        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as exc:
            last_err = exc
            if attempt >= retries:
                raise
            wait = backoff_sec * (2**attempt)
            print(f"[download] Transient error ({exc}), retrying in {wait:.1f}s")
            time.sleep(wait)

    raise RuntimeError(f"Failed to download {url}: {last_err}")
