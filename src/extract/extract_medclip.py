from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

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
    parser = argparse.ArgumentParser(description="Extract MedCLIP image features.")
    parser.add_argument("--manifest_paths", nargs="+", required=True)
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "features" / "medclip"),
    )
    parser.add_argument("--vision_backbone", choices=["resnet", "vit"], default="resnet")
    parser.add_argument("--feature_mode", choices=["global", "spatial"], default="global")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify_only", action="store_true")
    parser.add_argument("--missing_report_path", type=str, default=None)
    parser.add_argument("--failed_report_path", type=str, default=None)
    parser.add_argument("--save_dtype", choices=["float16", "float32"], default="float16")
    return parser.parse_args()


def build_model(args: argparse.Namespace):
    from medclip import MedCLIPModel, MedCLIPProcessor, MedCLIPVisionModel, MedCLIPVisionModelViT

    vision_cls = MedCLIPVisionModel if args.vision_backbone == "resnet" else MedCLIPVisionModelViT
    model = MedCLIPModel(vision_cls=vision_cls)
    model.from_pretrained()
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    processor = MedCLIPProcessor()
    return model, processor


def normalize_features(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def extract_resnet_spatial_features(model, pixel_values: torch.Tensor) -> torch.Tensor:
    vision_backbone = model.vision_model.model
    if pixel_values.shape[1] == 1:
        pixel_values = pixel_values.repeat((1, 3, 1, 1))

    x = vision_backbone.conv1(pixel_values)
    x = vision_backbone.bn1(x)
    x = vision_backbone.relu(x)
    x = vision_backbone.maxpool(x)

    x = vision_backbone.layer1(x)
    x = vision_backbone.layer2(x)
    x = vision_backbone.layer3(x)
    x = vision_backbone.layer4(x)

    x = x.flatten(2).transpose(1, 2)
    x = vision_backbone.fc(x)
    return normalize_features(x)


def extract_vit_spatial_features(model, pixel_values: torch.Tensor) -> torch.Tensor:
    vision_model = model.vision_model
    if pixel_values.shape[1] == 1:
        pixel_values = pixel_values.repeat((1, 3, 1, 1))

    output = vision_model.model(pixel_values)
    patch_tokens = output["last_hidden_state"][:, 1:, :]
    patch_tokens = vision_model.projection_head(patch_tokens)
    return normalize_features(patch_tokens)


def extract_image_features(model, pixel_values: torch.Tensor, vision_backbone: str, feature_mode: str) -> torch.Tensor:
    if feature_mode == "global":
        return model.encode_image(pixel_values).unsqueeze(1)

    if vision_backbone == "resnet":
        return extract_resnet_spatial_features(model, pixel_values)

    return extract_vit_spatial_features(model, pixel_values)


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

    model, processor = build_model(args)
    device = next(model.parameters()).device
    progress_bar = tqdm(sharded_image_paths, desc=f"Extracting MedCLIP shard {args.shard_index + 1}/{args.num_shards}")
    failed = 0

    for batch_paths in batched(sharded_image_paths, args.batch_size):
        image_ids = [image_id_from_path(path) for path in batch_paths]
        remaining_ids = []
        images = []
        for image_path, image_id in zip(batch_paths, image_ids):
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
            inputs = processor(
                text=[""] * len(images),
                images=images,
                return_tensors="pt",
                padding=True,
                max_length=77,
                truncation=True,
            )
            pixel_values = inputs["pixel_values"].to(device, non_blocking=True)
            with torch.inference_mode():
                features = extract_image_features(
                    model=model,
                    pixel_values=pixel_values,
                    vision_backbone=args.vision_backbone,
                    feature_mode=args.feature_mode,
                ).detach().cpu()

            for image_id, feature_tensor in zip(remaining_ids, features):
                feature_array = feature_tensor.numpy().astype(save_dtype, copy=False)
                save_feature_array(output_root, image_id, feature_array)

        progress_bar.update(len(batch_paths))

    progress_bar.close()
    print(f"Unreadable images skipped: {failed}. Failure report: {failed_report_path}")


if __name__ == "__main__":
    main()
