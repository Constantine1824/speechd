"""Generate (optional) and index official Libri2Mix / Libri3Mix dev & test pairs.

Supports two modes:
  1. Existing directory (`--root <Libri2Mix>`): indexes audio pairs to JSONL.
  2. Automated `--download`: clones `JorisCos/LibriMix`, fetches only the needed
     LibriSpeech splits (`dev-clean` / `test-clean`) and `wham_noise` splits
     (`cv` / `tt` when needed), generates ONLY the requested `freqs`/`modes`/
     `types` (e.g. 8k min dev/test — NOT the ~430 GB full dataset), and indexes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import soundfile as sf

from data.download import download_file, progress
from data.ingest_wham_noise import WHAM_NOISE_URL, extract_wham_splits

LIBRIMIX_REPO_URL = "https://github.com/JorisCos/LibriMix.git"
OPENSLR_LIBRISPEECH = {
    "dev-clean": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "test-clean": "https://www.openslr.org/resources/12/test-clean.tar.gz",
}


def _run_streaming(cmd: list[str], *, cwd: str | None = None) -> None:
    """Run a subprocess and forward stdout/stderr to Python stdout (visible in Colab)."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _has_all_splits(base: Path, splits: list[str], mix_type: str) -> bool:
    """Return True only if every requested split has at least one `.wav` in `mix_type`."""
    if not base.is_dir():
        return False
    for split in splits:
        mix_dir = base / split / mix_type
        if not mix_dir.is_dir() or next(mix_dir.glob("*.wav"), None) is None:
            return False
    return True


def _ensure_librimix_repo(work_dir: Path) -> Path:
    repo_dir = work_dir / "LibriMix"
    if not (repo_dir / "scripts" / "create_librimix_from_metadata.py").is_file():
        print(f"[libri2mix] Cloning {LIBRIMIX_REPO_URL} -> {repo_dir}")
        _run_streaming(["git", "clone", "--depth", "1", LIBRIMIX_REPO_URL, str(repo_dir)])
    return repo_dir


def _ensure_librispeech_eval_splits(ls_dir: Path, work_dir: Path) -> Path:
    for split, url in OPENSLR_LIBRISPEECH.items():
        if (ls_dir / split).is_dir():
            continue
        tar_path = download_file(url, work_dir / f"{split}.tar.gz", resume=True, desc=f"{split}.tar.gz")
        extract_parent = ls_dir.parent
        extract_parent.mkdir(parents=True, exist_ok=True)
        print(f"[libri2mix] Extracting {tar_path.name} -> {extract_parent}")
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            for member in progress(members, desc=f"Extracting {split}", unit="file"):
                tf.extract(member, path=extract_parent, filter="data")
        extracted = extract_parent / "LibriSpeech" / split
        target = ls_dir / split
        if extracted.is_dir() and extracted.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(extracted), str(target))
    return ls_dir


def _resolve_librimix_base(root: Path, num_sources: int, sample_rate_dir: str) -> Path:
    """Handle both `<root>/wav8k/min` and nested `<root>/Libri2Mix/wav8k/min`."""
    direct = root / sample_rate_dir
    if direct.is_dir():
        return direct
    nested = root / f"Libri{num_sources}Mix" / sample_rate_dir
    if nested.is_dir():
        return nested
    return direct


def generate_librimix_subset(
    out_root: str | Path,
    *,
    work_dir: str | Path,
    librispeech_dir: str | Path | None = None,
    wham_dir: str | Path | None = None,
    wham_zip: str | Path | None = None,
    num_sources: int = 2,
    sample_rate_dir: str = "wav8k/min",
    mix_type: str = "mix_clean",
    splits: list[str] | None = None,
) -> Path:
    """Download minimal inputs and generate the requested LibriMix eval subset only."""
    if "/" not in sample_rate_dir:
        raise ValueError(
            f"sample_rate_dir must look like 'wav8k/min' or 'wav8k/max', got {sample_rate_dir!r}"
        )

    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    out = Path(out_root)
    chosen_splits = splits or ["dev", "test"]

    freq, mode = sample_rate_dir.split("/", 1)
    freq_flag = freq.removeprefix("wav")  # e.g. "wav8k" -> "8k"

    repo_dir = _ensure_librimix_repo(wdir)
    ls_dir = Path(librispeech_dir) if librispeech_dir else wdir / "LibriSpeech"
    _ensure_librispeech_eval_splits(ls_dir, wdir)

    if wham_dir is not None and Path(wham_dir).is_dir():
        resolved_wham = Path(wham_dir)
    else:
        wham_splits = [
            s
            for s in ("cv", "tt")
            if (s == "cv" and "dev" in chosen_splits) or (s == "tt" and "test" in chosen_splits)
        ] or ["cv", "tt"]
        cached_wham = wdir / "wham_extracted"
        candidate_wham = cached_wham / "wham_noise" if (cached_wham / "wham_noise").is_dir() else cached_wham
        if all((candidate_wham / s).is_dir() and any((candidate_wham / s).glob("*.wav")) for s in wham_splits):
            print(f"[libri2mix] Reusing already-extracted WHAM! splits at {candidate_wham}")
            resolved_wham = candidate_wham
        else:
            zpath = Path(wham_zip) if wham_zip else download_file(
                WHAM_NOISE_URL, wdir / "wham_noise.zip", desc="wham_noise.zip"
            )
            resolved_wham = extract_wham_splits(zpath, cached_wham, splits=wham_splits)

    bundled_md = repo_dir / "metadata" / f"Libri{num_sources}Mix"
    eval_md_dir = wdir / f"eval_metadata_libri{num_sources}mix"
    if eval_md_dir.exists():
        shutil.rmtree(eval_md_dir)
    eval_md_dir.mkdir(parents=True, exist_ok=True)

    # Copy only requested eval split CSVs (excluding *_info.csv) so create_librimix_from_metadata
    # doesn't look for train-* splits.
    matched_csvs = []
    if bundled_md.is_dir():
        for csv_path in sorted(bundled_md.glob("*.csv")):
            lower = csv_path.name.lower()
            if lower.endswith("_info.csv"):
                continue
            if any(f"_{s}" in lower for s in chosen_splits):
                shutil.copy2(csv_path, eval_md_dir / csv_path.name)
                matched_csvs.append(csv_path.name)

    if not matched_csvs:
        # Regenerate metadata with the exact JorisCos/LibriMix three-script sequence.
        ls_md_dir = wdir / "librispeech_md"
        wham_md_dir = wdir / "wham_md"
        ls_md_dir.mkdir(parents=True, exist_ok=True)
        wham_md_dir.mkdir(parents=True, exist_ok=True)
        print("[libri2mix] Generating LibriSpeech, WHAM!, and LibriMix metadata CSVs...")
        subprocess.run(
            [
                sys.executable,
                str(repo_dir / "scripts" / "create_librispeech_metadata.py"),
                "--librispeech_dir",
                str(ls_dir),
            ],
            cwd=str(repo_dir),
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(repo_dir / "scripts" / "create_wham_metadata.py"),
                "--wham_dir",
                str(resolved_wham),
            ],
            cwd=str(repo_dir),
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(repo_dir / "scripts" / "create_librimix_metadata.py"),
                "--librispeech_dir",
                str(ls_dir),
                "--librispeech_md_dir",
                str(repo_dir / "metadata" / "LibriSpeech"),
                "--wham_dir",
                str(resolved_wham),
                "--wham_md_dir",
                str(repo_dir / "metadata" / "Wham_noise"),
                "--metadata_outdir",
                str(eval_md_dir),
                "--n_src",
                str(num_sources),
            ],
            check=True,
        )

    out.mkdir(parents=True, exist_ok=True)
    # create_librimix_from_metadata nests `Libri{n}Mix/` inside `--librimix_outdir`.
    librimix_outdir = out.parent if out.name == f"Libri{num_sources}Mix" else out
    base_dir = librimix_outdir / f"Libri{num_sources}Mix" / sample_rate_dir
    # Remove any incomplete split folders left by an aborted run (LibriMix skips existing dirs).
    for split in chosen_splits:
        split_dir = base_dir / split
        mix_dir = split_dir / mix_type
        if split_dir.is_dir() and (not mix_dir.is_dir() or next(mix_dir.glob("*.wav"), None) is None):
            print(f"[libri2mix] Removing incomplete split dir before regenerating: {split_dir}")
            shutil.rmtree(split_dir)

    # JorisCos/LibriMix bug: process_utterance unconditionally calls write_noise(),
    # but only creates the `noise/` subdir when `mix_both` or `mix_single` is in `--types`.
    gen_types = [mix_type] if mix_type in {"mix_both", "mix_single"} else [mix_type, "mix_both"]

    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "create_librimix_from_metadata.py"),
        "--librispeech_dir",
        str(ls_dir),
        "--wham_dir",
        str(resolved_wham),
        "--metadata_dir",
        str(eval_md_dir),
        "--librimix_outdir",
        str(librimix_outdir),
        "--n_src",
        str(num_sources),
        "--freqs",
        freq_flag,
        "--modes",
        mode,
        "--types",
        *gen_types,
    ]
    print(f"[libri2mix] Generating Libri{num_sources}Mix ({freq_flag}/{mode}/{'+'.join(gen_types)}) -> {librimix_outdir}")
    _run_streaming(cmd)
    return out


def ingest_libri2mix(
    root_dir: str | Path,
    out_manifest: str | Path,
    *,
    splits: list[str] | None = None,
    mix_type: str = "mix_clean",
    num_sources: int = 2,
    sample_rate_dir: str = "wav8k/min",
    max_items: int | None = None,
    download: bool = False,
    work_dir: str | Path | None = None,
    librispeech_dir: str | Path | None = None,
    wham_dir: str | Path | None = None,
    wham_zip: str | Path | None = None,
    relative_paths: bool = False,
) -> Path:
    """Index official Libri2Mix/Libri3Mix mixture + reference stem paths into JSONL.

    If `download=True` and `<root>/<sample_rate_dir>` is missing, automatically
    generates the requested subset via `JorisCos/LibriMix` first.
    """
    root = Path(root_dir)
    base = _resolve_librimix_base(root, num_sources, sample_rate_dir)
    expected_splits = splits or ["dev", "test"]

    if download and not _has_all_splits(base, expected_splits, mix_type):
        wdir = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / "speechsep_librimix"
        generate_librimix_subset(
            root,
            work_dir=wdir,
            librispeech_dir=librispeech_dir,
            wham_dir=wham_dir,
            wham_zip=wham_zip,
            num_sources=num_sources,
            sample_rate_dir=sample_rate_dir,
            mix_type=mix_type,
            splits=splits,
        )
        base = _resolve_librimix_base(root, num_sources, sample_rate_dir)

    if not base.is_dir():
        raise FileNotFoundError(
            f"LibriMix directory not found: {base}. "
            f"Pass --download to auto-generate it, or check --root and --sr-dir."
        )

    chosen_splits = splits or [s for s in ("dev", "test") if (base / s).is_dir()]
    if not chosen_splits:
        raise ValueError(f"No dev/test split folders found under {base}")

    dest = Path(out_manifest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    def _fmt_path(p: Path) -> str:
        resolved = p.resolve()
        if relative_paths:
            try:
                return str(resolved.relative_to(dest.resolve().parent)).replace("\\", "/")
            except ValueError:
                pass
        return str(resolved)

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for split in chosen_splits:
                split_dir = base / split
                mix_dir = split_dir / mix_type
                src_dirs = [split_dir / f"s{i}" for i in range(1, num_sources + 1)]
                if not mix_dir.is_dir():
                    raise FileNotFoundError(f"Mix directory not found: {mix_dir}")
                for sdir in src_dirs:
                    if not sdir.is_dir():
                        raise FileNotFoundError(f"Source directory not found: {sdir}")

                mix_files = sorted(mix_dir.glob("*.wav"))
                if max_items is not None:
                    mix_files = mix_files[: max(0, max_items - count)]
                print(f"[libri2mix] {split}/{mix_type}: {len(mix_files)} mixture(s)")

                for mix_path in progress(mix_files, desc=f"Indexing Libri{num_sources}Mix {split}", unit="mix"):
                    sources = [sdir / mix_path.name for sdir in src_dirs]
                    if not all(p.is_file() for p in sources):
                        continue

                    info = sf.info(mix_path)
                    entry = {
                        "mix_id": f"{split}_{mix_path.stem}",
                        "split": split,
                        "mix_type": mix_type,
                        "mixture": _fmt_path(mix_path),
                        "sources": [_fmt_path(p) for p in sources],
                        "sample_rate": int(info.samplerate),
                        "duration_sec": round(float(info.duration), 4),
                        "num_sources": num_sources,
                    }
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    count += 1

                if max_items is not None and count >= max_items:
                    break
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    print(f"[libri2mix] Indexed {count} evaluation pair(s) -> {dest}")
    return dest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-generate & index Libri2Mix/Libri3Mix eval sets")
    parser.add_argument("--root", required=True, help="Path to Libri2Mix directory (created if --download)")
    parser.add_argument("--out", required=True, help="Output eval_manifest.jsonl path")
    parser.add_argument("--download", action="store_true", help="Auto-generate missing subset via JorisCos/LibriMix")
    parser.add_argument("--work-dir", default=None, help="Temp directory for cloned LibriMix and downloads")
    parser.add_argument("--librispeech-dir", default=None, help="Reuse existing extracted LibriSpeech dir")
    parser.add_argument("--wham-dir", default=None, help="Reuse existing extracted wham_noise dir")
    parser.add_argument("--wham-zip", default=None, help="Reuse existing wham_noise.zip (extracts needed splits only)")
    parser.add_argument("--splits", nargs="*", default=None, help="Splits to index (default: dev test)")
    parser.add_argument(
        "--mix-type",
        default="mix_clean",
        choices=["mix_clean", "mix_both", "mix_single"],
        help="Mixture folder name (default: mix_clean)",
    )
    parser.add_argument("--num-sources", type=int, default=2, help="Number of speakers (2 or 3)")
    parser.add_argument("--sr-dir", default="wav8k/min", help="Relative subdir (default: wav8k/min)")
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap for quick tests")
    parser.add_argument("--relative-paths", action="store_true", help="Store paths relative to manifest dir")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ingest_libri2mix(
        root_dir=args.root,
        out_manifest=args.out,
        splits=args.splits,
        mix_type=args.mix_type,
        num_sources=args.num_sources,
        sample_rate_dir=args.sr_dir,
        max_items=args.max_items,
        download=args.download,
        work_dir=args.work_dir,
        librispeech_dir=args.librispeech_dir,
        wham_dir=args.wham_dir,
        wham_zip=args.wham_zip,
        relative_paths=args.relative_paths,
    )


if __name__ == "__main__":
    main()
