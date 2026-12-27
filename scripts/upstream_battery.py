#!/usr/bin/env python3
"""Fetch pinned upstream OpenEvolve examples and Legion experiments for real benchmarks.

Keeps upstream benchmark code completely outside `src/evoswarm/`.
Usage:
    python scripts/upstream_battery.py list
    python scripts/upstream_battery.py fetch openevolve function_minimization
    python scripts/upstream_battery.py fetch legion smallmath
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

OPENEVOLVE_REF = "d306198106d450d1c334c87ac303eb7751d65835"
LEGION_REF = "0a195b7c72e176e56b66aad9544192f91da046db"

CATALOG = {
    "openevolve": {
        "repo": "algorithmicsuperintelligence/openevolve",
        "ref": OPENEVOLVE_REF,
        "prefix": "examples",
        "items": [
            "function_minimization",
            "circle_packing",
            "algotune/lu_factorization",
            "alphaevolve_math_problems/second_autocorr_ineq",
            "rust_adaptive_sort",
        ],
    },
    "legion": {
        "repo": "huggingface/legion",
        "ref": LEGION_REF,
        "prefix": "experiments",
        "items": [
            "smallmath",
            "s3-maze",
            "aops-math",
            "programbench",
        ],
    },
}


def _fetch_dir(repo: str, ref: str, remote_path: str, dest: Path) -> None:
    url = f"https://api.github.com/repos/{repo}/contents/{remote_path}?ref={ref}"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    dest.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        target = dest / entry["name"]
        if entry["type"] == "dir":
            _fetch_dir(repo, ref, entry["path"], target)
        elif entry["type"] == "file" and entry.get("download_url"):
            with urllib.request.urlopen(entry["download_url"], timeout=60) as f:
                target.write_bytes(f.read())
            print(f"fetched {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch pinned upstream benchmark examples.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    fp = sub.add_parser("fetch")
    fp.add_argument("source", choices=sorted(CATALOG))
    fp.add_argument("item")
    fp.add_argument("--dest", default=".cache/upstream")
    args = parser.parse_args()

    if args.cmd == "list":
        for src, meta in CATALOG.items():
            print(f"{src} ({meta['repo']}@{meta['ref'][:8]}):")
            for item in meta["items"]:
                print(f"  - {item}")
        return 0

    meta = CATALOG[args.source]
    remote_path = f"{meta['prefix']}/{args.item}"
    dest = Path(args.dest) / args.source / args.item
    _fetch_dir(meta["repo"], meta["ref"], remote_path, dest)
    print(f"done -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
