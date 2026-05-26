#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge captions, anatomy-region selection, coordinates, and hard negatives into the FG-CLIP training format."
    )
    parser.add_argument("--records_json", type=str, required=True, help="Base JSON list with image/caption records.")
    parser.add_argument(
        "--coordinates_json",
        type=str,
        required=True,
        help="JSON file produced by segment_regions.py containing image-level anatomy bounding boxes.",
    )
    parser.add_argument(
        "--selected_regions_jsonl",
        type=str,
        required=True,
        help="JSONL file produced by select_regions.py after optional manual parsing/cleanup.",
    )
    parser.add_argument(
        "--hard_negatives_jsonl",
        type=str,
        default=None,
        help="Optional JSONL file produced by generate_hard_negatives.py.",
    )
    parser.add_argument("--output_json", type=str, required=True)
    return parser.parse_args()


def load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path: Optional[str]) -> List[Dict[str, Any]]:
    if path is None:
        return []
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def try_parse_json_string(raw_output: Any) -> Any:
    if isinstance(raw_output, (dict, list)):
        return raw_output
    if raw_output is None:
        return None
    text = str(raw_output).strip()
    if not text:
        return None

    first_json_char = min([idx for idx in [text.find("{"), text.find("[")] if idx != -1], default=-1)
    if first_json_char > 0:
        text = text[first_json_char:]

    for suffix in ("", "\n"):
        candidate = f"{text}{suffix}".strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def build_coordinate_lookup(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, List[float]]]:
    lookup: Dict[str, Dict[str, List[float]]] = {}
    for row in rows:
        image_path = row.get("image") or row.get("f_path") or row.get("image_path")
        coordinates = row.get("coordinates") or row.get("region_boxes") or {}
        if image_path:
            lookup[str(image_path)] = coordinates
    return lookup


def build_hard_negative_lookup(rows: List[Dict[str, Any]]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for row in rows:
        sentence = str(row.get("input", "")).strip()
        parsed = try_parse_json_string(row.get("raw_output"))
        if sentence and isinstance(parsed, str) and parsed.strip():
            lookup[sentence] = parsed.strip()
        elif sentence and isinstance(row.get("raw_output"), str):
            lookup[sentence] = str(row["raw_output"]).strip()
    return lookup


def normalize_selected_regions(rows: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    lookup: Dict[str, List[str]] = {}
    for row in rows:
        sentence = str(row.get("input", "")).strip()
        parsed = try_parse_json_string(row.get("raw_output"))
        required_regions: List[str] = []
        if isinstance(parsed, dict):
            raw_regions = parsed.get("required_anatomy_parts", [])
            if isinstance(raw_regions, list):
                required_regions = [str(item).strip() for item in raw_regions if str(item).strip()]
        if sentence:
            lookup[sentence] = required_regions
    return lookup


def extract_observation_rows(record: Dict[str, Any]) -> List[str]:
    if isinstance(record.get("observations"), list):
        return [str(item.get("obs_text", "")).strip() for item in record["observations"] if item.get("obs_text")]
    if isinstance(record.get("sentences"), list):
        return [str(item).strip() for item in record["sentences"] if str(item).strip()]
    if isinstance(record.get("caption"), str):
        return [record["caption"].strip()]
    if isinstance(record.get("report"), str):
        return [record["report"].strip()]
    return []


def main() -> None:
    args = parse_args()
    records = load_json(args.records_json)
    coordinates = build_coordinate_lookup(load_json(args.coordinates_json))
    selected_regions = normalize_selected_regions(load_jsonl(args.selected_regions_jsonl))
    hard_negatives = build_hard_negative_lookup(load_jsonl(args.hard_negatives_jsonl))

    merged_records: List[Dict[str, Any]] = []
    for record in records:
        image_path = (
            record.get("f_path")
            or record.get("image")
            or record.get("image_path")
            or record.get("path")
        )
        caption = record.get("caption") or record.get("report") or record.get("findings") or ""
        if not image_path:
            continue

        image_coordinates = coordinates.get(str(image_path), {})
        observations = []
        for sentence in extract_observation_rows(record):
            regions = []
            for region_name in selected_regions.get(sentence, []):
                bbox = image_coordinates.get(region_name)
                if bbox is None:
                    continue
                regions.append({"region_name": region_name, "bbox": bbox})

            observation = {
                "obs_text": sentence,
                "regions": regions,
            }
            hard_negative = hard_negatives.get(sentence)
            if hard_negative:
                observation["hard_negatives"] = [hard_negative]
            observations.append(observation)

        merged_records.append(
            {
                "caption": str(caption).strip(),
                "f_path": str(image_path),
                "observations": observations,
            }
        )

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(merged_records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
