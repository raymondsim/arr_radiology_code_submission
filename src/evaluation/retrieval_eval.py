#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute retrieval metrics from precomputed image/text embeddings.")
    parser.add_argument("--image_embeddings", type=str, required=True)
    parser.add_argument("--text_embeddings", type=str, required=True)
    parser.add_argument(
        "--pair_json",
        type=str,
        default=None,
        help="Optional JSON list containing aligned image-text pairs. If omitted, the embeddings are assumed to be index-aligned.",
    )
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--output_json", type=str, default=None)
    return parser.parse_args()


def load_embedding_file(path: str) -> torch.Tensor:
    file_path = Path(path)
    if file_path.suffix == ".pt":
        payload = torch.load(file_path, map_location="cpu")
        if isinstance(payload, dict):
            for key in ("embeddings", "image_embeddings", "text_embeddings", "features"):
                if key in payload:
                    payload = payload[key]
                    break
        tensor = torch.as_tensor(payload)
        return tensor.float()
    if file_path.suffix == ".npy":
        return torch.from_numpy(np.load(file_path)).float()
    raise ValueError(f"Unsupported embedding file: {path}")


def normalize_rows(tensor: torch.Tensor) -> torch.Tensor:
    return tensor / tensor.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def compute_recall(similarity: torch.Tensor, ks: List[int]) -> Dict[str, float]:
    ranks = similarity.argsort(dim=1, descending=True)
    targets = torch.arange(similarity.shape[0]).unsqueeze(1)
    hits = ranks.eq(targets)
    target_ranks = hits.float().argmax(dim=1)

    metrics: Dict[str, float] = {}
    for k in ks:
        metrics[f"recall@{k}"] = float((target_ranks < k).float().mean().item())
    metrics["mean_rank"] = float((target_ranks + 1).float().mean().item())
    metrics["median_rank"] = float((target_ranks + 1).float().median().item())
    return metrics


def main() -> None:
    args = parse_args()
    image_embeddings = normalize_rows(load_embedding_file(args.image_embeddings))
    text_embeddings = normalize_rows(load_embedding_file(args.text_embeddings))

    if image_embeddings.shape[0] != text_embeddings.shape[0]:
        raise ValueError(
            "This evaluator assumes one aligned image embedding and one aligned text embedding per example. "
            "Provide prefiltered arrays of equal length."
        )

    similarity = image_embeddings @ text_embeddings.T
    image_to_text = compute_recall(similarity, args.ks)
    text_to_image = compute_recall(similarity.T, args.ks)
    results = {
        "num_examples": int(image_embeddings.shape[0]),
        "image_to_text": image_to_text,
        "text_to_image": text_to_image,
    }

    if args.output_json is not None:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
