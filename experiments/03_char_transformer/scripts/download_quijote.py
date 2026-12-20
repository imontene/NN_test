#!/usr/bin/env python3
"""
Download Don Quijote de la Mancha (Project Gutenberg #2000, public domain),
clean it, build a compact character-level vocabulary, and export binary
train.bin / val.bin (uint8 token IDs) + vocab.json + vocab_utf8.txt so
Python, C++17, Rust, and ASM x86-64 SSE read the exact same token streams.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

MIRRORS = [
    "https://www.gutenberg.org/cache/epub/2000/pg2000.txt",
    "https://www.gutenberg.org/files/2000/2000-0.txt",
]

TARGET_CHARS = 200_000
TRAIN_FRAC = 0.90


def download_text() -> str:
    last_err: Exception | None = None
    try:
        import requests  # uses certifi bundle reliably on Windows
    except ImportError:
        requests = None

    for url in MIRRORS:
        try:
            print(f"Downloading {url} ...")
            headers = {"User-Agent": "NN_test-Quijote-Downloader/1.0"}
            if requests is not None:
                resp = requests.get(url, headers=headers, timeout=30)
                resp.raise_for_status()
                resp.encoding = "utf-8-sig"
                return resp.text
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read().decode("utf-8-sig", errors="replace")
        except Exception as exc:
            last_err = exc
            print(f"  Mirror failed ({exc}), trying next...", file=sys.stderr)
    raise RuntimeError(f"Failed to download Don Quijote: {last_err}")


def clean_quijote(raw: str) -> str:
    # Start directly at the famous opening of Chapter I
    anchor = "En un lugar de la Mancha"
    idx = raw.find(anchor)
    if idx != -1:
        text = raw[idx:]
    else:
        text = raw

    # Normalize line endings and rare typographic punctuation into clean Spanish charset
    replacements = {
        "\r\n": "\n",
        "\r": "\n",
        "\u00ab": '"',
        "\u00bb": '"',
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2014": "-",
        "\u2013": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\t": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Collapse excessive blank lines while preserving paragraphs
    lines = [line.strip() for line in text.split("\n")]
    cleaned = "\n".join(line for line in lines if line)

    # Keep only characters that appear with reasonable frequency (>= 10 times) so vocab stays compact
    snippet = cleaned[: TARGET_CHARS + 10_000]
    counts: dict[str, int] = {}
    for ch in snippet:
        counts[ch] = counts.get(ch, 0) + 1
    filtered = "".join(ch for ch in snippet if counts[ch] >= 10)
    return filtered[:TARGET_CHARS]


def main() -> None:
    default_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    vocab_json = data_dir / "vocab.json"
    vocab_txt = data_dir / "vocab_chars.txt"

    if train_bin.exists() and val_bin.exists() and vocab_json.exists() and vocab_txt.exists():
        meta = json.loads(vocab_json.read_text(encoding="utf-8"))
        print(f"[OK] Don Quijote dataset already ready (vocab={meta['vocab_size']}, train={meta['train_tokens']}, val={meta['val_tokens']}).")
        return

    raw = download_text()
    text = clean_quijote(raw)

    chars = sorted(set(text))
    assert len(chars) <= 255, f"Vocab too large for uint8: {len(chars)}"
    stoi = {ch: i for i, ch in enumerate(chars)}

    ids = bytes(stoi[ch] for ch in text)
    split = int(len(ids) * TRAIN_FRAC)
    train_ids = ids[:split]
    val_ids = ids[split:]

    (data_dir / "quijote_clean.txt").write_text(text, encoding="utf-8")
    train_bin.write_bytes(train_ids)
    val_bin.write_bytes(val_ids)

    # Prompt token IDs for deterministic autoregressive generation benchmark
    prompt = "En un lugar de la Mancha, de cuyo nombre"
    prompt_ids = [stoi[ch] for ch in prompt if ch in stoi]

    meta = {
        "source": "Don Quijote de la Mancha (Miguel de Cervantes, Project Gutenberg #2000)",
        "vocab_size": len(chars),
        "total_tokens": len(ids),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "chars": chars,
        "prompt": prompt,
        "prompt_ids": prompt_ids,
    }
    vocab_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Simple machine-readable vocab file for C/C++/Rust:
    # Line 1: vocab_size
    # Line 2: space-separated prompt token IDs
    # Next vocab_size lines: hex-encoded UTF-8 bytes of each character
    lines = [
        str(len(chars)),
        " ".join(str(x) for x in prompt_ids),
    ]
    for ch in chars:
        lines.append(ch.encode("utf-8").hex())
    vocab_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"[OK] Prepared Don Quijote dataset in {data_dir}\n"
        f"     vocab_size={len(chars)}, train_tokens={len(train_ids):,}, val_tokens={len(val_ids):,}\n"
        f"     prompt='{prompt}' ({len(prompt_ids)} tokens)"
    )


if __name__ == "__main__":
    main()
