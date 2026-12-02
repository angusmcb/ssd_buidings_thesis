#!/usr/bin/env python3
"""Extract a reference-complete compact OSM history PBF for configured coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-valid-through", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = arguments()
    if shutil.which("osmium") is None:
        raise FileNotFoundError("osmium-tool is required")
    for path in (args.source, args.source_manifest, args.coverage):
        if not path.is_file():
            raise FileNotFoundError(path)
    source_manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    valid_through = datetime.fromisoformat(args.history_valid_through).astimezone(UTC)
    coverage = gpd.read_file(args.coverage).to_crs(4326)
    if coverage.empty or coverage.geometry.is_empty.any() or not coverage.geometry.is_valid.all():
        raise ValueError("coverage must contain valid non-empty geometry")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(f"{args.output.stem}.part-{os.getpid()}{args.output.suffix}")
    command = [
        "osmium",
        "extract",
        "--with-history",
        "--strategy",
        "complete_ways",
        "--polygon",
        str(args.coverage),
        str(args.source),
        "-o",
        str(partial),
    ]
    try:
        subprocess.run(command, check=True)
        fileinfo = subprocess.run(
            ["osmium", "fileinfo", "--extended", str(partial)],
            check=True,
            text=True,
            capture_output=True,
        ).stdout
        output_sha256 = sha256(partial)
        partial.replace(args.output)
    finally:
        partial.unlink(missing_ok=True)

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "derivation": "osmium extract --with-history --strategy complete_ways",
        "source_path": str(args.source),
        "source_size_bytes": args.source.stat().st_size,
        "source_sha256": source_manifest.get("output_sha256"),
        "source_manifest": source_manifest,
        "coverage_file": args.coverage.name,
        "coverage_sha256": sha256(args.coverage),
        "coverage_bounds_wgs84": list(coverage.geometry.union_all().bounds),
        "selection_source_csv_sha256": coverage.iloc[0].get("source_csv_sha256"),
        "history_valid_through": valid_through.isoformat().replace("+00:00", "Z"),
        "output_file": args.output.name,
        "output_size_bytes": args.output.stat().st_size,
        "output_sha256": output_sha256,
        "osmium_fileinfo": fileinfo,
        "command": command,
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {args.output} ({args.output.stat().st_size / 1_000_000:.1f} MB, "
        f"sha256={output_sha256})",
        flush=True,
    )


if __name__ == "__main__":
    main()
