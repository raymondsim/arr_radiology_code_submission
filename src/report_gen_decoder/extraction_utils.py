from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np


SPECIAL_IMAGE_PATH_REDIRECTS = {}


def load_manifest_records(manifest_path: Path) -> List[Dict]:
    if manifest_path.suffix == ".jsonl":
        with manifest_path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    if manifest_path.suffix == ".json":
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and "records" in payload:
            return payload["records"]

    raise ValueError(f"Unsupported manifest format: {manifest_path}")


def collect_unique_image_paths(
    manifest_paths: Sequence[str],
    max_samples: int | None = None,
) -> List[str]:
    unique_image_paths: List[str] = []
    seen_image_ids = set()

    for manifest_path_str in manifest_paths:
        records = load_manifest_records(Path(manifest_path_str))
        for record in records:
            raw_path = ""
            for field_name in ("image", "image_path"):
                value = record.get(field_name)
                if value is not None:
                    raw_path = str(value).strip()
                if raw_path:
                    break

            if not raw_path or raw_path.lower() in {"none", "nan", "null"}:
                continue

            image_id = image_id_from_path(raw_path)
            if image_id in seen_image_ids:
                continue

            seen_image_ids.add(image_id)
            unique_image_paths.append(raw_path)

            if max_samples is not None and len(unique_image_paths) >= max_samples:
                return unique_image_paths

    return unique_image_paths


def select_shard(items: Sequence[str], num_shards: int, shard_index: int) -> List[str]:
    if num_shards < 1:
        raise ValueError("--num_shards must be at least 1.")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard_index must be in [0, num_shards).")
    return list(items[shard_index::num_shards])


def verify_feature_coverage(
    manifest_paths: Sequence[str],
    output_root: Path,
    missing_report_path: Path | None = None,
) -> List[str]:
    missing_image_ids: List[str] = []
    image_paths = collect_unique_image_paths(manifest_paths)
    for image_path in image_paths:
        image_id = image_id_from_path(image_path)
        if not (output_root / f"{image_id}.npy").exists():
            missing_image_ids.append(image_id)

    if missing_report_path is not None:
        missing_report_path.parent.mkdir(parents=True, exist_ok=True)
        with missing_report_path.open("w", encoding="utf-8") as handle:
            for image_id in missing_image_ids:
                handle.write(f"{image_id}\n")

    total = len(image_paths)
    present = total - len(missing_image_ids)
    print(f"Verification summary: {present}/{total} feature files present in {output_root}")
    if missing_image_ids:
        preview = ", ".join(missing_image_ids[:10])
        print(f"Missing {len(missing_image_ids)} features. First few ids: {preview}")
    else:
        print("All expected features are present.")

    return missing_image_ids


def resolve_image_path(raw_path: str, image_root: str) -> Path:
    path = Path(raw_path)
    root = Path(image_root)
    if path.is_absolute():
        resolved_path = path
    else:
        candidates = []
        if path.parts and path.parts[0] == "mimic":
            candidates.append(root / Path(*path.parts[1:]))
        candidates.append(root / path)

        resolved_path = candidates[0]
        for candidate in candidates:
            if candidate.exists():
                resolved_path = candidate
                break

    redirected_path = SPECIAL_IMAGE_PATH_REDIRECTS.get(resolved_path)
    if redirected_path is not None and not resolved_path.exists() and redirected_path.exists():
        return redirected_path
    return resolved_path


def image_id_from_path(raw_path: str) -> str:
    return Path(raw_path).stem


def save_feature_array(output_root: Path, image_id: str, feature_array: np.ndarray) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    np.save(output_root / f"{image_id}.npy", feature_array)


def append_failed_record(report_path: Path, payload: Dict) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def batched(items: Sequence[str], batch_size: int) -> Iterable[List[str]]:
    for start_index in range(0, len(items), batch_size):
        yield list(items[start_index : start_index + batch_size])
