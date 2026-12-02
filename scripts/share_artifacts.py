"""Pack and unpack gitignored processed bundles and 10 mV feature caches for teammate sharing.

Usage (Sender — Person 1 / Person 2):
    python scripts/share_artifacts.py pack --output optisoh_shared_data.zip

Usage (Receiver — Person 3 on Windows 11 or WSL2):
    python scripts/share_artifacts.py unpack --archive optisoh_shared_data.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][share_artifacts][%(levelname)s] %(message)s")
logger = logging.getLogger("share_artifacts")

MANIFEST_NAME = "manifest_sha256.json"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_shareable_files(
    root: Path,
    datasets: List[str],
    include_processed: bool = True,
    include_cache: bool = True,
) -> List[Path]:
    """Collect processed (.pkl, .csv, .md) and cached (.npz) artifacts relative to root."""
    files: List[Path] = []
    if include_processed:
        proc_dir = root / "data" / "processed"
        if proc_dir.exists():
            for ds in datasets:
                for p in sorted(proc_dir.glob(f"{ds}*")):
                    if p.is_file() and p.name != ".gitkeep":
                        files.append(p)

    if include_cache:
        cache_dir = root / "data" / "cache"
        if cache_dir.exists():
            for ds in datasets:
                ds_dir = cache_dir / ds
                if ds_dir.exists():
                    for p in sorted(ds_dir.glob("window_*.npz")):
                        if p.is_file():
                            files.append(p)
    return files


def pack_artifacts(
    output_zip: Path,
    root: Path = REPO_ROOT,
    datasets: List[str] | None = None,
    include_processed: bool = True,
    include_cache: bool = True,
) -> Dict[str, dict]:
    """Create a verified .zip bundle ready for Google Drive / OneDrive / Telegram transfer."""
    ds_list = datasets or ["nasa", "oxford", "sandia"]
    files = collect_shareable_files(root, ds_list, include_processed=include_processed, include_cache=include_cache)
    if not files:
        raise FileNotFoundError(
            f"No processed or cached files found under {root / 'data'} for datasets={ds_list}. "
            "Run build_processed.py / build_cache.py first."
        )

    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, dict] = {}

    with zipfile.ZipFile(output_zip, mode="w") as zf:
        for file_path in files:
            rel_posix = file_path.relative_to(root).as_posix()
            # .npz files are already zlib-compressed; ZIP_STORED avoids wasted double-compression CPU time
            compress_type = zipfile.ZIP_STORED if file_path.suffix == ".npz" else zipfile.ZIP_DEFLATED
            compresslevel = None if compress_type == zipfile.ZIP_STORED else 6
            zf.write(file_path, arcname=rel_posix, compress_type=compress_type, compresslevel=compresslevel)
            manifest[rel_posix] = {
                "size_bytes": int(file_path.stat().st_size),
                "sha256": _sha256_file(file_path),
            }
        zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2, sort_keys=True))

    size_mb = output_zip.stat().st_size / (1024 * 1024)
    n_pkl = sum(1 for k in manifest if k.endswith(".pkl"))
    n_npz = sum(1 for k in manifest if k.endswith(".npz"))
    logger.info(f"Packed {len(manifest)} files ({n_pkl} .pkl, {n_npz} .npz) -> {output_zip} ({size_mb:.1f} MB)")
    return manifest


def unpack_artifacts(archive_zip: Path, root: Path = REPO_ROOT) -> Dict[str, dict]:
    """Extract a shared .zip archive into root and verify every file's SHA-256 digest."""
    archive_zip = Path(archive_zip)
    if not archive_zip.exists():
        raise FileNotFoundError(f"Archive not found: {archive_zip}")

    root_resolved = Path(root).resolve()
    with zipfile.ZipFile(archive_zip, mode="r") as zf:
        if MANIFEST_NAME not in zf.namelist():
            raise ValueError(f"Archive {archive_zip} is missing {MANIFEST_NAME}.")
        manifest: Dict[str, dict] = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))

        for rel_posix, meta in manifest.items():
            dest = (root_resolved / Path(rel_posix)).resolve()
            if not str(dest).startswith(str(root_resolved)):
                raise ValueError(f"Refusing unsafe path outside repository root: {rel_posix}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(rel_posix) as src_f, open(dest, "wb") as dst_f:
                for chunk in iter(lambda: src_f.read(1024 * 1024), b""):
                    dst_f.write(chunk)

            actual_sha = _sha256_file(dest)
            if actual_sha != meta["sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch after extracting {rel_posix}: expected {meta['sha256']}, got {actual_sha}"
                )

    n_pkl = sum(1 for k in manifest if k.endswith(".pkl"))
    n_npz = sum(1 for k in manifest if k.endswith(".npz"))
    logger.info(
        f"Unpacked and SHA-256 verified {len(manifest)} files ({n_pkl} .pkl, {n_npz} .npz) into {root_resolved}"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack or unpack shared optiSoh data/cache artifacts (.zip).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Bundle data/processed and data/cache into a verified .zip file.")
    p_pack.add_argument("--output", default="optisoh_shared_data.zip", help="Output .zip path.")
    p_pack.add_argument("--datasets", nargs="+", default=["nasa", "oxford", "sandia"])
    p_pack.add_argument("--skip-cache", action="store_true", help="Pack only data/processed (omit data/cache).")

    p_unpack = sub.add_parser("unpack", help="Extract and verify a shared .zip archive into the repository root.")
    p_unpack.add_argument("--archive", required=True, help="Path to optisoh_shared_data.zip.")

    args = parser.parse_args()
    if args.command == "pack":
        pack_artifacts(
            output_zip=Path(args.output),
            datasets=list(args.datasets),
            include_processed=True,
            include_cache=not args.skip_cache,
        )
    else:
        unpack_artifacts(archive_zip=Path(args.archive))
    return 0


if __name__ == "__main__":
    sys.exit(main())
