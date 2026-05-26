from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from report_gen_decoder.extraction_utils import (  # noqa: E402
    append_failed_record,
    batched,
    collect_unique_image_paths,
    image_id_from_path,
    resolve_image_path,
    save_feature_array,
    select_shard,
    verify_feature_coverage,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract RadCLIP image features.")
    parser.add_argument("--manifest_paths", nargs="+", required=True)
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "features" / "radclip"),
    )
    parser.add_argument("--model_name_or_path", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument(
        "--weights_path",
        type=str,
        default="checkpoints/radclip/RadCLIP.pth",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify_only", action="store_true")
    parser.add_argument("--missing_report_path", type=str, default=None)
    parser.add_argument("--failed_report_path", type=str, default=None)
    parser.add_argument("--save_dtype", choices=["float16", "float32"], default="float16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    save_dtype = np.float16 if args.save_dtype == "float16" else np.float32

    if args.verify_only:
        missing_report_path = Path(args.missing_report_path) if args.missing_report_path else None
        missing_ids = verify_feature_coverage(args.manifest_paths, output_root, missing_report_path)
        raise SystemExit(1 if missing_ids else 0)

    if args.image_root is None:
        raise ValueError("--image_root is required unless --verify_only is used.")

    image_paths = collect_unique_image_paths(args.manifest_paths, max_samples=args.max_samples)
    sharded_image_paths = select_shard(image_paths, args.num_shards, args.shard_index)
    if not sharded_image_paths:
        print("No images assigned to this shard.")
        return
    failed_report_path = (
        Path(args.failed_report_path)
        if args.failed_report_path
        else output_root / f"failed_images_shard_{args.shard_index + 1}_of_{args.num_shards}.jsonl"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.model_name_or_path).to(device)
    weights = torch.load(args.weights_path, map_location=device)
    model.load_state_dict(weights)
    model = model.eval()
    processor = CLIPProcessor.from_pretrained(args.model_name_or_path)
    progress_bar = tqdm(sharded_image_paths, desc=f"Extracting RadCLIP shard {args.shard_index + 1}/{args.num_shards}")
    failed = 0

    for batch_paths in batched(sharded_image_paths, args.batch_size):
        remaining_ids = []
        images = []
        for image_path in batch_paths:
            image_id = image_id_from_path(image_path)
            output_path = output_root / f"{image_id}.npy"
            if output_path.exists() and not args.overwrite:
                continue
            resolved_path = resolve_image_path(image_path, args.image_root)
            try:
                with Image.open(resolved_path) as image:
                    images.append(image.convert("RGB"))
            except (FileNotFoundError, OSError, UnidentifiedImageError, ValueError) as exc:
                failed += 1
                append_failed_record(
                    failed_report_path,
                    {
                        "image_id": image_id,
                        "relative_path": image_path,
                        "resolved_path": str(resolved_path),
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                progress_bar.set_postfix_str(f"skipped unreadable: {image_path}")
                continue
            remaining_ids.append(image_id)

        if images:
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.inference_mode():
                vision_outputs = model.vision_model(pixel_values=inputs["pixel_values"])
                features = model.visual_projection(vision_outputs.last_hidden_state[:, 1:, :])
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                features = features.detach().cpu()

            for image_id, feature_tensor in zip(remaining_ids, features):
                feature_array = feature_tensor.numpy().astype(save_dtype, copy=False)
                save_feature_array(output_root, image_id, feature_array)

        progress_bar.update(len(batch_paths))

    progress_bar.close()
    print(f"Unreadable images skipped: {failed}. Failure report: {failed_report_path}")


if __name__ == "__main__":
    main()
