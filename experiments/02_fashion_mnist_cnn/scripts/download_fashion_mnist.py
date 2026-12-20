#!/usr/bin/env python3
"""Download and decompress the official Fashion-MNIST dataset (IDX binary format)."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

MIRRORS = [
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
]

# (gz_filename, gz_md5, expected_uncompressed_bytes)
FILES = {
    "train-images-idx3-ubyte": ("train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d", 47040016),
    "train-labels-idx1-ubyte": ("train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe", 60008),
    "t10k-images-idx3-ubyte": ("t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79", 7840016),
    "t10k-labels-idx1-ubyte": ("t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310", 10008),
}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(gz_name: str, dest_gz: Path) -> None:
    last_err: Exception | None = None
    for base in MIRRORS:
        url = base + gz_name
        try:
            print(f"Downloading {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "NN_test-FashionMNIST-Downloader/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, dest_gz.open("wb") as out:
                shutil.copyfileobj(resp, out)
            return
        except Exception as exc:
            last_err = exc
            print(f"  Mirror failed ({exc}), trying next...", file=sys.stderr)
    raise RuntimeError(f"Failed to download {gz_name} from all mirrors: {last_err}")


def main() -> None:
    default_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    for raw_name, (gz_name, expected_gz_md5, expected_size) in FILES.items():
        raw_path = data_dir / raw_name
        if raw_path.exists() and raw_path.stat().st_size == expected_size:
            print(f"[OK] {raw_name} already present ({expected_size:,} bytes).")
            continue

        gz_path = data_dir / gz_name
        download_file(gz_name, gz_path)

        actual_gz_md5 = md5_file(gz_path)
        if actual_gz_md5 != expected_gz_md5:
            gz_path.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 mismatch for {gz_name}: expected {expected_gz_md5}, got {actual_gz_md5}")

        print(f"Decompressing {gz_name} -> {raw_name} ...")
        with gzip.open(gz_path, "rb") as f_in, raw_path.open("wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        gz_path.unlink(missing_ok=True)

        actual_size = raw_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(f"Size mismatch for {raw_name}: expected {expected_size}, got {actual_size}")
        print(f"[OK] {raw_name} verified ({actual_size:,} bytes, gz MD5: {actual_gz_md5}).")

    print(f"\nAll Fashion-MNIST files ready in: {data_dir}")


if __name__ == "__main__":
    main()
