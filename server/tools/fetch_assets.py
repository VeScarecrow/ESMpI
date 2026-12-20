# -*- coding: utf-8 -*-
"""Download the ESMpI ONNX model assets from the GitHub Release.

The two ONNX files (fp32 ~566 MB, int8 ~144 MB) exceed GitHub's 100 MB per-file
git limit, so they are distributed as Release assets instead of living in the
repository. The small assets the server also needs (``esmpi_svr.npz`` and
``esm2_vocab.json``) ARE committed, so a fresh clone already has them; this
script only fetches the big ONNX model(s).

Examples (run from anywhere):
    python server/tools/fetch_assets.py            # fp32 only (recommended, ~566 MB)
    python server/tools/fetch_assets.py --all      # both fp32 and int8 (~710 MB)
    python server/tools/fetch_assets.py --backend int8

The release is tagged ``v1.0.0``; pass ``--tag`` if you use a different tag.
Files are written next to the server's other assets (``server/assets/``) and
existing files are left untouched unless ``--force`` is given.
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request

REPO = "VeScarecrow/ESMpI"
DEFAULT_TAG = "v1.0.0"
ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "assets")
MODELS = {"fp32": "esm2_150m_fp32.onnx", "int8": "esm2_150m_int8.onnx"}


def fetch(name: str, tag: str, force: bool) -> None:
    dest = os.path.join(ASSET_DIR, name)
    if os.path.exists(dest) and not force:
        print(f"  {name}: already present, skipping ({os.path.getsize(dest)/1e6:.0f} MB)")
        return
    url = f"https://github.com/{REPO}/releases/download/{tag}/{name}"
    print(f"  {name}: downloading from {url}")
    os.makedirs(ASSET_DIR, exist_ok=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done/1e6:.0f}/{total/1e6:.0f} MB", end="", flush=True)
    os.replace(tmp, dest)
    print(f"\r    done -> {dest} ({done/1e6:.0f} MB)          ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=list(MODELS), default="fp32",
                    help="which model to fetch (default fp32)")
    ap.add_argument("--all", action="store_true", help="fetch both fp32 and int8")
    ap.add_argument("--tag", default=DEFAULT_TAG, help=f"release tag (default {DEFAULT_TAG})")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    wanted = list(MODELS) if args.all else [args.backend]
    print(f"ESMpI assets -> {os.path.abspath(ASSET_DIR)} (release {args.tag})")
    for backend in wanted:
        try:
            fetch(MODELS[backend], args.tag, args.force)
        except Exception as exc:                       # network / 404 / disk
            print(f"  ERROR fetching {MODELS[backend]}: {exc}", file=sys.stderr)
            print("  Check the release tag and your network, or download manually from\n"
                  f"  https://github.com/{REPO}/releases", file=sys.stderr)
            return 1
    print("All requested assets are in place.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
