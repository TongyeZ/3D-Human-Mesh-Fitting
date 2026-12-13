#!/usr/bin/env python3
"""Create per-dataset, per-activity manifests without moving source data.

Inputs are clip-level JSONL manifests with at least ``clip_id`` and either an
``activity`` or ``label`` field. Existing source and split fields are retained.
The script intentionally does not infer frame labels from descriptions or
expand fall intervals: each dataset needs a reviewed adapter for those schemas.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DATASETS = {
    "OmniFall": "OMNIFALL",
    "GMDCSA24": "GMDCSA24",
    "Le2i": "UBFC_FallDataset",
    "EDF": "EDF",
}

ACTIVITY_ALIASES = {
    "fall": "fall",
    "falls": "fall",
    "falling": "fall",
    "adl": "adl",
    "normal": "adl",
    "nonfall": "adl",
    "non-fall": "adl",
    "nofall": "adl",
    "no-fall": "adl",
}


def normalize_activity(value: Any) -> str:
    """Normalize explicit binary activity labels; preserve unknowns as unknown."""
    if value is None:
        return "unknown"
    key = re.sub(r"\s+", " ", str(value).strip().lower())
    return ACTIVITY_ALIASES.get(key, "unknown")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def parse_manifest_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("use DATASET_ID=PATH")
    dataset_id, raw_path = value.split("=", 1)
    if dataset_id not in DATASETS.values():
        choices = ", ".join(DATASETS.values())
        raise argparse.ArgumentTypeError(f"unknown dataset ID {dataset_id!r}; choose {choices}")
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"manifest does not exist: {path}")
    return dataset_id, path


def prepare(manifests: dict[str, Path], out: Path) -> None:
    out = out.expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists; choose a new version: {out}")
    out.mkdir(parents=True)
    summary = []

    for dataset_name, dataset_id in DATASETS.items():
        dataset_out = out / dataset_id
        dataset_out.mkdir()
        source_manifest = manifests.get(dataset_id)
        if source_manifest is None:
            status = {
                "dataset_id": dataset_id,
                "dataset_name": dataset_name,
                "status": "not_prepared",
                "clips": 0,
                "note": "No reviewed clip manifest supplied; no files were moved or relabeled.",
            }
            (dataset_out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            summary.append(status)
            continue

        rows = read_jsonl(source_manifest)
        clip_ids = set()
        buckets: dict[str, list[dict[str, Any]]] = {"fall": [], "adl": [], "unknown": []}
        for line_number, row in enumerate(rows, 1):
            clip_id = row.get("clip_id")
            if not clip_id:
                raise ValueError(f"{source_manifest}:{line_number}: missing clip_id")
            if clip_id in clip_ids:
                raise ValueError(f"{source_manifest}:{line_number}: duplicate clip_id {clip_id!r}")
            clip_ids.add(clip_id)
            activity = normalize_activity(row.get("activity", row.get("label")))
            enriched = {**row, "dataset_id": dataset_id, "activity": activity}
            buckets[activity].append(enriched)

        for activity, activity_rows in buckets.items():
            target = dataset_out / f"{activity}.jsonl"
            with target.open("x", encoding="utf-8") as stream:
                for row in activity_rows:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

        counts = {key: len(value) for key, value in buckets.items()}
        status = {
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "status": "manifest_processed",
            "source_manifest": str(source_manifest),
            "clips": len(rows),
            "activity_counts": counts,
            "unknown_activity_policy": "Keep unknown labels in unknown.jsonl; never infer from free-text descriptions.",
        }
        (dataset_out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        summary.append(status)

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        action="append",
        type=parse_manifest_arg,
        default=[],
        metavar="DATASET_ID=PATH",
        help="Reviewed clip JSONL manifest; repeat for each prepared dataset.",
    )
    parser.add_argument("--out", required=True, type=Path, help="New output directory; it must not already exist.")
    args = parser.parse_args()
    manifests = dict(args.manifest)
    if len(manifests) != len(args.manifest):
        parser.error("each dataset can be supplied only once")
    prepare(manifests, args.out)


if __name__ == "__main__":
    main()
