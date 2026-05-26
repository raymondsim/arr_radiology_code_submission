#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Iterable, List

import cv2
import numpy as np
import skimage.io
import torch
import torchxrayvision as xrv
import torchvision
from tqdm import tqdm


REGION_NAMES = [
    "Left Clavicle",
    "Right Clavicle",
    "Left Scapula",
    "Right Scapula",
    "Left Lung",
    "Right Lung",
    "Left Hilus Pulmonis",
    "Right Hilus Pulmonis",
    "Heart",
    "Aorta",
    "Facies Diaphragmatica",
    "Mediastinum",
    "Weasand",
    "Spine",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict anatomy bounding boxes with TorchXRayVision.")
    parser.add_argument("--image_root", type=str, required=True, help="Root directory for relative image paths.")
    parser.add_argument(
        "--input_json",
        type=str,
        default=None,
        help="JSON file containing either a list of image paths or records with image path fields.",
    )
    parser.add_argument(
        "--input_txt",
        type=str,
        default=None,
        help="Optional text file containing one relative image path per line.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="data/processed/region_coordinates.json",
        help="Path to the output JSON file.",
    )
    return parser.parse_args()


def ensure_chw(image_array: np.ndarray) -> np.ndarray:
    if image_array.ndim == 2:
        return image_array[None, :, :]
    if image_array.ndim == 3:
        if image_array.shape[2] == 1:
            return image_array[:, :, 0][None, :, :]
        return image_array.mean(axis=2)[None, ...]
    raise ValueError(f"Unexpected image shape {image_array.shape}")


def load_image_paths(args: argparse.Namespace) -> List[str]:
    if args.input_json is None and args.input_txt is None:
        raise ValueError("Provide either --input_json or --input_txt.")

    image_paths: List[str] = []
    if args.input_txt is not None:
        image_paths.extend(
            [line.strip() for line in Path(args.input_txt).read_text(encoding="utf-8").splitlines() if line.strip()]
        )

    if args.input_json is not None:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("--input_json must contain a list.")
        for item in payload:
            if isinstance(item, str):
                image_paths.append(item)
                continue
            if isinstance(item, dict):
                for field_name in ("image", "image_path", "f_path", "path"):
                    value = item.get(field_name)
                    if value:
                        image_paths.append(str(value))
                        break

    deduplicated: List[str] = []
    seen = set()
    for image_path in image_paths:
        if image_path in seen:
            continue
        seen.add(image_path)
        deduplicated.append(image_path)
    return deduplicated


def main() -> None:
    args = parse_args()
    image_root = Path(args.image_root)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    image_paths = load_image_paths(args)
    seg_model = xrv.baseline_models.chestx_det.PSPNet().cuda()
    transform = torchvision.transforms.Compose(
        [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(512)]
    )

    results = []
    for relative_path in tqdm(image_paths, desc="Segmenting regions"):
        full_path = image_root / relative_path
        original_image = skimage.io.imread(full_path)
        normalized = xrv.datasets.normalize(original_image, 255)
        chw = ensure_chw(normalized)
        image_tensor = torch.from_numpy(transform(chw)).to("cuda")

        with torch.no_grad():
            prediction = seg_model(image_tensor)

        region_boxes = {}
        for region_name, region_map in zip(REGION_NAMES, prediction.detach().cpu().squeeze(0).numpy()):
            region_map = 1 / (1 + np.exp(-region_map))
            region_map = (region_map > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(region_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            x, y, width, height = cv2.boundingRect(contours[0])
            region_boxes[region_name] = [int(x), int(y), int(x + width), int(y + height)]

        results.append({"image": relative_path, "coordinates": region_boxes})

    output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
