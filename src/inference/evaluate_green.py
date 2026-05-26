from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

DEFAULT_INFERENCE_DIR = PROJECT_ROOT / "outputs" / "inference"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "outputs" / "green_eval"
DEFAULT_HF_HOME = PROJECT_ROOT / ".cache" / "huggingface"
DEFAULT_HF_HUB_CACHE = DEFAULT_HF_HOME / "hub"
DEFAULT_TRANSFORMERS_CACHE = DEFAULT_HF_HOME / "transformers"
DEFAULT_GREEN_MODEL_NAME = "StanfordAIMI/GREEN-radllama2-7b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate report-generation JSON files with GREEN."
    )
    parser.add_argument(
        "--input-json",
        action="append",
        default=[],
        help="Absolute or relative path to one inference JSON file. Repeat for multiple files.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(DEFAULT_INFERENCE_DIR),
        help=f"Directory searched when --input-json is not provided (default: {DEFAULT_INFERENCE_DIR})",
    )
    parser.add_argument(
        "--filename-glob",
        type=str,
        default="*_test.json",
        help="Glob used inside --input-dir when --input-json is not provided.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
        help=f"Directory where GREEN outputs are written (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--green-model-name",
        type=str,
        default=DEFAULT_GREEN_MODEL_NAME,
        help="Hugging Face model name for GREEN.",
    )
    parser.add_argument(
        "--green-model-output-dir",
        type=str,
        default=None,
        help="Directory passed to GREEN for model artifacts. Defaults to <output-dir>/green_model_cache.",
    )
    parser.add_argument(
        "--hf-home",
        type=str,
        default=str(DEFAULT_HF_HOME),
        help=f"Hugging Face cache root (default: {DEFAULT_HF_HOME})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Truncate prediction/reference text to this many whitespace tokens.",
    )
    parser.add_argument(
        "--keep-empty-references",
        action="store_true",
        help="Keep rows whose reference text is empty.",
    )
    parser.add_argument(
        "--no-write-examples-csv",
        action="store_true",
        help="Do not write the per-example GREEN CSV.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force GREEN to run on CPU.",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        type=str,
        default=None,
        help="Optional CUDA_VISIBLE_DEVICES override. Useful outside Slurm or for manual GPU selection.",
    )
    return parser.parse_args()


def configure_environment(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    hf_home = Path(args.hf_home).expanduser().resolve()
    hf_hub_cache = hf_home / "hub"
    transformers_cache = hf_home / "transformers"
    output_dir = Path(args.output_dir).expanduser().resolve()

    for path in (hf_home, hf_hub_cache, transformers_cache, output_dir):
        path.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_hub_cache))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(transformers_cache))

    green_model_output_dir = (
        Path(args.green_model_output_dir).expanduser().resolve()
        if args.green_model_output_dir is not None
        else output_dir / "green_model_cache"
    )
    green_model_output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir, green_model_output_dir, hf_hub_cache, transformers_cache


def clean_report_text(text: Any, max_tokens: int = 512) -> str:
    if text is None:
        text = ""
    text = " ".join(str(text).split())
    if max_tokens is not None and max_tokens > 0:
        text = " ".join(text.split()[:max_tokens])
    return text


def extract_first_non_empty(record: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = record.get(key)
        if value is None:
            continue
        text = clean_report_text(value, max_tokens=None)
        if text:
            return text
    return ""


def load_report_json(input_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with input_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError(f"Expected top-level 'records' list in {input_path}")
        metadata = {key: value for key, value in payload.items() if key != "records"}
        return records, metadata

    if isinstance(payload, list):
        return payload, {}

    raise ValueError(f"Unsupported JSON structure in {input_path}: {type(payload)}")


def to_optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {key: to_jsonable(subvalue) for key, subvalue in value.items()}
    if isinstance(value, list):
        return [to_jsonable(subvalue) for subvalue in value]
    if isinstance(value, tuple):
        return [to_jsonable(subvalue) for subvalue in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(subvalue) for subvalue in value.tolist()]
    if isinstance(value, (np.floating, float)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def prepare_pairs(
    records: list[dict[str, Any]],
    max_tokens: int = 512,
    keep_empty_references: bool = False,
) -> tuple[list[str], list[str], list[dict[str, Any]], dict[str, Any]]:
    predictions: list[str] = []
    references: list[str] = []
    scored_records: list[dict[str, Any]] = []
    skipped_examples: list[dict[str, Any]] = []
    skipped_empty_references = 0

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            skipped_examples.append({"index": index, "reason": "record_is_not_a_dict"})
            continue

        prediction = clean_report_text(
            extract_first_non_empty(
                record,
                ["generated_caption", "generated_report", "generated", "report"],
            ),
            max_tokens=max_tokens,
        )
        reference = clean_report_text(
            extract_first_non_empty(
                record,
                ["impression", "ground_truth", "labels", "reference"],
            ),
            max_tokens=max_tokens,
        )

        if not keep_empty_references and not reference:
            skipped_empty_references += 1
            skipped_examples.append(
                {
                    "index": index,
                    "id": record.get("id") or record.get("study_id") or index,
                    "reason": "empty_reference",
                }
            )
            continue

        predictions.append(prediction)
        references.append(reference)
        scored_records.append(
            {
                "index": index,
                "id": record.get("id") or record.get("study_id") or index,
                "study_id": record.get("study_id"),
                "image_path": record.get("image_path"),
                "input_prompt": record.get("input_prompt", ""),
                "prediction": prediction,
                "reference": reference,
            }
        )

    stats = {
        "num_input_records": len(records),
        "num_scored_records": len(scored_records),
        "num_skipped_empty_references": skipped_empty_references,
        "skipped_examples_preview": skipped_examples[:20],
    }
    return predictions, references, scored_records, stats


def summarize_green_examples(
    examples_df: pd.DataFrame,
    n: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    ranked = examples_df.assign(
        _green_sort=pd.to_numeric(examples_df["green_score"], errors="coerce")
    )
    lowest = (
        ranked.sort_values(["_green_sort", "index"], ascending=[True, True], na_position="last")
        .head(n)
        .drop(columns="_green_sort")
    )
    highest = (
        ranked.sort_values(["_green_sort", "index"], ascending=[False, True], na_position="last")
        .head(n)
        .drop(columns="_green_sort")
    )
    return {
        "lowest_green_examples": to_jsonable(lowest.to_dict(orient="records")),
        "highest_green_examples": to_jsonable(highest.to_dict(orient="records")),
    }


GREEN_SCORER_CACHE: dict[tuple[str, str, bool], Any] = {}


def get_green_scorer(model_name: str, model_output_dir: Path, cpu: bool):
    from green_score import GREEN

    cache_key = (model_name, str(model_output_dir), cpu)
    if cache_key not in GREEN_SCORER_CACHE:
        GREEN_SCORER_CACHE[cache_key] = GREEN(
            model_name,
            output_dir=str(model_output_dir),
            cpu=cpu,
        )
    return GREEN_SCORER_CACHE[cache_key]


def evaluate_report_json_with_green(
    input_path: Path,
    output_dir: Path,
    green_model_name: str,
    green_model_output_dir: Path,
    max_tokens: int,
    keep_empty_references: bool,
    write_examples_csv: bool,
    cpu: bool,
) -> dict[str, Any]:
    records, metadata = load_report_json(input_path)
    predictions, references, scored_records, stats = prepare_pairs(
        records,
        max_tokens=max_tokens,
        keep_empty_references=keep_empty_references,
    )

    if not predictions:
        raise ValueError(f"No valid prediction/reference pairs found in {input_path}")

    green_scorer = get_green_scorer(green_model_name, green_model_output_dir, cpu=cpu)
    mean, std, green_score_list, summary, result_df = green_scorer(references, predictions)

    if len(result_df) != len(scored_records):
        raise ValueError(
            f"GREEN returned {len(result_df)} rows for {len(scored_records)} inputs in {input_path}"
        )

    drop_columns = [column for column in ["reference", "predictions"] if column in result_df.columns]
    examples_df = pd.concat(
        [
            pd.DataFrame(scored_records).reset_index(drop=True),
            result_df.drop(columns=drop_columns).reset_index(drop=True),
        ],
        axis=1,
    )
    examples_df["green_score"] = pd.to_numeric(examples_df["green_score"], errors="coerce")

    output_dir.mkdir(parents=True, exist_ok=True)
    examples_csv_path = output_dir / f"{input_path.stem}_green_examples.csv"
    if write_examples_csv:
        examples_df.to_csv(examples_csv_path, index=False)

    output_path = output_dir / f"{input_path.stem}_green_eval.json"
    results = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "max_tokens": max_tokens,
            "keep_empty_references": keep_empty_references,
            "green_model_name": green_model_name,
            "green_model_output_dir": str(green_model_output_dir),
            "write_examples_csv": write_examples_csv,
            "cpu": cpu,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "source_metadata": metadata,
        "data_stats": stats,
        "metrics": {
            "green_mean": to_optional_float(mean),
            "green_std": to_optional_float(std),
            "green_median": to_optional_float(examples_df["green_score"].median()),
            "green_min": to_optional_float(examples_df["green_score"].min()),
            "green_max": to_optional_float(examples_df["green_score"].max()),
            "num_none_scores": int(examples_df["green_score"].isna().sum()),
        },
        "details": {
            "examples_csv": str(examples_csv_path) if write_examples_csv else None,
            "green_summary": summary,
            "green_scores": [to_optional_float(score) for score in green_score_list],
            **summarize_green_examples(examples_df),
        },
    }

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(results), handle, indent=2, ensure_ascii=False)

    return to_jsonable(results)


def resolve_input_paths(args: argparse.Namespace) -> list[Path]:
    if args.input_json:
        paths = [Path(path).expanduser().resolve() for path in args.input_json]
    else:
        input_dir = Path(args.input_dir).expanduser().resolve()
        paths = sorted(
            path
            for path in input_dir.glob(args.filename_glob)
            if not path.name.endswith("_eval.json")
        )

    if not paths:
        raise ValueError("No input files found. Provide --input-json or adjust --input-dir/--filename-glob.")

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

    return paths


def build_summary_path(output_dir: Path, results: list[dict[str, Any]]) -> Path:
    if len(results) == 1:
        input_stem = Path(results[0]["input_file"]).stem
        return output_dir / f"{input_stem}_green_summary.csv"
    return output_dir / f"{datetime.now().strftime('%y%m%d-%H%M%S')}_green_summary.csv"


def main() -> None:
    args = parse_args()
    output_dir, green_model_output_dir, hf_hub_cache, transformers_cache = configure_environment(args)
    input_paths = resolve_input_paths(args)

    print(f"Input files ({len(input_paths)}):")
    for input_path in input_paths:
        print(f"- {input_path}")
    print(f"Output dir:            {output_dir}")
    print(f"GREEN model:           {args.green_model_name}")
    print(f"GREEN output dir:      {green_model_output_dir}")
    print(f"HF_HOME:               {os.environ['HF_HOME']}")
    print(f"HF_HUB_CACHE:          {hf_hub_cache}")
    print(f"TRANSFORMERS_CACHE:    {transformers_cache}")
    print(f"CUDA_VISIBLE_DEVICES:  {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print(f"CPU mode:              {args.cpu}")

    all_results = []
    for input_path in input_paths:
        print(f"\nEvaluating: {input_path}")
        result = evaluate_report_json_with_green(
            input_path=input_path,
            output_dir=output_dir,
            green_model_name=args.green_model_name,
            green_model_output_dir=green_model_output_dir,
            max_tokens=args.max_tokens,
            keep_empty_references=args.keep_empty_references,
            write_examples_csv=not args.no_write_examples_csv,
            cpu=args.cpu,
        )
        all_results.append(result)
        print(
            "Saved:"
            f" {result['output_file']}"
            f" (mean={result['metrics']['green_mean']},"
            f" scored={result['data_stats']['num_scored_records']})"
        )

    summary_rows = []
    for result in all_results:
        row = {
            "input_file": Path(result["input_file"]).name,
            "model_name": result.get("source_metadata", {}).get("model_name", ""),
            "num_scored_records": result["data_stats"]["num_scored_records"],
            **result["metrics"],
            "examples_csv": result["details"].get("examples_csv"),
            "eval_json": result["output_file"],
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values("input_file").reset_index(drop=True)
    summary_path = build_summary_path(output_dir, all_results)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSaved summary CSV to: {summary_path}")
    if not summary_df.empty:
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
