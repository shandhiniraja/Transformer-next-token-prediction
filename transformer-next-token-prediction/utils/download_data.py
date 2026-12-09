"""Optional: download a larger public text corpus.

Usage:
    python -m utils.download_data              # Tiny Shakespeare (default, ~1.1 MB)

The project already ships with data/tiny_shakespeare.txt, so this is only
needed if the file is missing or you want to re-download it.
"""
from __future__ import annotations

import sys
import urllib.request

from utils.helpers import DATA_DIR, ensure_dirs

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download(url: str = URL, filename: str = "tiny_shakespeare.txt") -> None:
    ensure_dirs()
    target = DATA_DIR / filename
    print(f"Downloading {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read()
    except Exception as exc:  # noqa: BLE001 - friendly message for beginners
        print(f"Download failed: {exc}", file=sys.stderr)
        print("Please download the file manually and save it as", target, file=sys.stderr)
        sys.exit(1)
    target.write_bytes(data)
    print(f"Saved {len(data):,} bytes to {target}")


if __name__ == "__main__":
    download()
