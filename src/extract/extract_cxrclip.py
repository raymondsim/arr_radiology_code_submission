from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

CXRCLIP_ROOT = (PROJECT_ROOT / "external" / "cxr-clip").resolve()
if str(CXRCLIP_ROOT) not in sys.path:
    sys.path.insert(0, str(CXRCLIP_ROOT))

from cxrclip.data.data_utils import load_transform, transform_image  # noqa: E402
from cxrclip.model import CXRClip  # noqa: E402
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
    parser = argparse.ArgumentParser(description="Extract CXR-CLIP image features.")
    parser.add_argument("--manifest_paths", nargs="+", required=True)
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "features" / "cxrclip"),
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints/cxrclip/r50_m.tar",
    )
    parser.add_argument("--cache_dir", type=str, default=str(PROJECT_ROOT / ".cache"))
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


def build_model(args: argparse.Namespace):
    checkpoint = torch.load(args.checkpoint_path, map_location="cpu")
    cfg = checkpoint["config"]
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["tokenizer"]["pretrained_model_name_or_path"],
        cache_dir=args.cache_dir,
    )
    model = CXRClip(
        model_config=cfg["model"],
        all_loss_config=cfg["loss"],
        tokenizer=tokenizer,
    )
    model.load_state_dict(checkpoint["model"], strict=False)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    image_transforms = load_transform("test", transform_config=cfg["transform"])
    return model, image_transforms


def extract_batch_features(model, pixel_values: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        spatial_features = model.image_encoder(pixel_values, return_spatial=True)
        if spatial_features.dim() == 4:
            features = spatial_features.permute(0, 2, 3, 1).contiguous()
            if model.projection:
                features = model.image_projection(features)
            features = features.view(features.shape[0], -1, features.shape[-1])
        elif spatial_features.dim() == 3:
            features = spatial_features[:, 1:, :] if spatial_features.shape[1] > 1 else spatial_features
            if model.projection:
                features = model.image_projection(features)
        else:
            raise ValueError(f"Unexpected CXR-CLIP image feature shape: {tuple(spatial_features.shape)}")

        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return features.detach().cpu()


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

    model, image_transforms = build_model(args)
    device = next(model.parameters()).device
    progress_bar = tqdm(sharded_image_paths, desc=f"Extracting CXR-CLIP shard {args.shard_index + 1}/{args.num_shards}")
    failed = 0

    for batch_paths in batched(sharded_image_paths, args.batch_size):
        image_ids = [image_id_from_path(path) for path in batch_paths]
        unresolved_indices = []
        batch_tensors = []
        for batch_index, image_path in enumerate(batch_paths):
            output_path = output_root / f"{image_ids[batch_index]}.npy"
            if output_path.exists() and not args.overwrite:
                continue
            resolved_path = resolve_image_path(image_path, args.image_root)
            try:
                with Image.open(resolved_path) as image:
                    image = image.convert("RGB")
                    batch_tensors.append(transform_image(image_transforms, image, normalize="imagenet"))
            except (FileNotFoundError, OSError, UnidentifiedImageError, ValueError) as exc:
                failed += 1
                append_failed_record(
                    failed_report_path,
                    {
                        "image_id": image_ids[batch_index],
                        "relative_path": image_path,
                        "resolved_path": str(resolved_path),
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                progress_bar.set_postfix_str(f"skipped unreadable: {image_path}")
                continue
            unresolved_indices.append(batch_index)

        if batch_tensors:
            pixel_values = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
            feature_batch = extract_batch_features(model, pixel_values)
            for feature_index, batch_index in enumerate(unresolved_indices):
                feature_array = feature_batch[feature_index].numpy().astype(save_dtype, copy=False)
                save_feature_array(output_root, image_ids[batch_index], feature_array)

        progress_bar.update(len(batch_paths))

    progress_bar.close()
    print(f"Unreadable images skipped: {failed}. Failure report: {failed_report_path}")


if __name__ == "__main__":
    main()
