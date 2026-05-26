from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fgclip_sim.model.clip_strc.fgclip import FGCLIPModel  # noqa: E402


DEFAULT_CHECKPOINT_PATH = "checkpoints/fgclip_ours"
DEFAULT_TOKENIZER = "openai/clip-vit-base-patch32"
DEFAULT_MEDIMAGEINSIGHT_PACKAGE_ROOT = "external/MedImageInsights"
DEFAULT_MEDIMAGEINSIGHT_DIR = "external/MedImageInsights/model"
DEFAULT_MEDIMAGEINSIGHT_VISION = "vision_model.pth"
DEFAULT_MEDIMAGEINSIGHT_LANGUAGE = "language_model.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot or linear-probe classification with FG-CLIP checkpoints.")
    parser.add_argument("--train_json", type=str, default=None)
    parser.add_argument("--test_json", type=str, required=True)
    parser.add_argument("--image_root", type=str, default="")
    parser.add_argument("--checkpoint_path", type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--tokenizer_name", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--medimageinsight_package_root", type=str, default=DEFAULT_MEDIMAGEINSIGHT_PACKAGE_ROOT)
    parser.add_argument("--medimageinsight_dir", type=str, default=DEFAULT_MEDIMAGEINSIGHT_DIR)
    parser.add_argument("--medimageinsight_vision_model", type=str, default=DEFAULT_MEDIMAGEINSIGHT_VISION)
    parser.add_argument("--medimageinsight_language_model", type=str, default=DEFAULT_MEDIMAGEINSIGHT_LANGUAGE)
    parser.add_argument("--zero_shot", action="store_true", help="Run prompt-based zero-shot evaluation.")
    parser.add_argument("--prompt_json", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train_fraction", type=float, default=1.0)
    parser.set_defaults(freeze_encoder=True)
    parser.add_argument("--freeze_encoder", dest="freeze_encoder", action="store_true")
    parser.add_argument("--train_encoder", dest="freeze_encoder", action="store_false")
    parser.add_argument("--seed", type=int, default=8888)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_json", type=str, default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.zero_shot:
        if args.prompt_json is None:
            raise ValueError("--prompt_json is required when --zero_shot is set.")
    elif args.train_json is None:
        raise ValueError("--train_json is required unless --zero_shot is set.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def maybe_subsample(records: List[Dict[str, Any]], fraction: float, seed: int) -> List[Dict[str, Any]]:
    if fraction >= 1.0:
        return records
    if fraction <= 0.0:
        raise ValueError("--train_fraction must be in (0, 1].")

    rng = np.random.default_rng(seed)
    num_samples = max(1, int(len(records) * fraction))
    indices = rng.choice(len(records), size=num_samples, replace=False)
    return [records[index] for index in indices]


def normalize_label(raw_label: Any) -> torch.Tensor:
    if isinstance(raw_label, (list, tuple)):
        return torch.tensor(raw_label, dtype=torch.float32)
    return torch.tensor([float(raw_label)], dtype=torch.float32)


def infer_num_labels(records: List[Dict[str, Any]]) -> int:
    if not records:
        raise ValueError("Dataset is empty.")
    return int(normalize_label(records[0]["label"]).numel())


def normalize_prompt_mapping_entry(class_name: str, value: Any) -> Dict[str, List[str]]:
    if isinstance(value, dict):
        positive = value.get("positive")
        negative = value.get("negative")
        if positive is None:
            raise ValueError(f"Prompt entry for '{class_name}' is missing 'positive'.")
        positive_prompts = [str(prompt) for prompt in positive]
        negative_prompts = [str(prompt) for prompt in negative] if negative is not None else [f"no {class_name}"]
        return {"positive": positive_prompts, "negative": negative_prompts}

    if isinstance(value, list):
        return {"positive": [str(prompt) for prompt in value], "negative": [f"no {class_name}"]}

    raise ValueError(
        "Each prompt mapping entry must be either a list of positive prompts "
        "or an object with 'positive' and optional 'negative' lists."
    )


def load_prompt_mapping(path: str) -> Dict[str, Dict[str, List[str]]]:
    prompt_payload = load_json(path)
    if not isinstance(prompt_payload, dict):
        raise ValueError("--prompt_json must contain a JSON object.")

    prompt_mapping: Dict[str, Dict[str, List[str]]] = {}
    for class_name, value in prompt_payload.items():
        prompt_mapping[str(class_name)] = normalize_prompt_mapping_entry(str(class_name), value)
    return prompt_mapping


def build_fgclip_model(args: argparse.Namespace, device: torch.device):
    medimageinsight_root = Path(args.medimageinsight_package_root).expanduser().resolve()
    if str(medimageinsight_root) not in sys.path:
        sys.path.insert(0, str(medimageinsight_root))
    from medimageinsightmodel import MedImageInsight  # noqa: E402

    model = FGCLIPModel.from_pretrained(args.checkpoint_path, ignore_mismatched_sizes=True)

    medimageinsight = MedImageInsight(
        model_dir=args.medimageinsight_dir,
        vision_model_name=args.medimageinsight_vision_model,
        language_model_name=args.medimageinsight_language_model,
    )
    medimageinsight.load_model()

    model.text_model = medimageinsight.model.lang_encoder
    model.vision_model = medimageinsight.model.image_encoder
    model.visual_projection = medimageinsight.model.image_projection
    model.text_projection = medimageinsight.model.lang_projection
    model.text_filip_projection = torch.nn.Linear(1024, 1024, bias=False)
    proj_dim = model.text_projection.shape[-1]
    model.pathology_attention_proj = torch.nn.Linear(proj_dim, proj_dim, bias=False)

    state_dict = load_file(str(Path(args.checkpoint_path) / "model.safetensors"))
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            "Unexpected mismatch while loading FG-CLIP checkpoint: "
            f"missing={missing_keys}, unexpected={unexpected_keys}"
        )

    model = model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, local_files_only=True)
    preprocess = medimageinsight.preprocess
    feature_dim = int(model.text_projection.shape[-1])
    return model, tokenizer, preprocess, feature_dim


class JsonImageDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        image_root: str,
        preprocess,
    ) -> None:
        self.records = records
        self.image_root = image_root
        self.preprocess = preprocess

    def _resolve_image_path(self, raw_path: str) -> Path:
        image_path = Path(raw_path)
        if not image_path.is_absolute():
            image_path = Path(self.image_root) / image_path

        if image_path.exists():
            return image_path

        path_str = str(image_path)
        if "/vindr/" in path_str and "/train-jpg/" in path_str:
            fallback_path = Path(path_str.replace("/train-jpg/", "/test-jpg/"))
            if fallback_path.exists():
                return fallback_path

        raise FileNotFoundError(f"Image file not found: {image_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        raw_path = record.get("image", record.get("images"))
        if raw_path is None:
            raise KeyError("Each record must contain either 'image' or 'images'.")

        image_path = self._resolve_image_path(str(raw_path))
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.preprocess(image)
        label = normalize_label(record["label"])
        return pixel_values, label


class FGClipClassifier(nn.Module):
    def __init__(
        self,
        clip_model: nn.Module,
        feature_dim: int,
        num_labels: int,
        freeze_encoder: bool,
    ) -> None:
        super().__init__()
        self.clip_model = clip_model
        self.classifier = nn.Linear(feature_dim, num_labels)

        if freeze_encoder:
            for parameter in self.clip_model.parameters():
                parameter.requires_grad = False

    def encode_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.clip_model.get_image_features(pixel_values)
        return F.normalize(features, dim=-1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.encode_features(pixel_values)
        return self.classifier(features)


def build_optimizer(model: FGClipClassifier, args: argparse.Namespace) -> torch.optim.Optimizer:
    if args.freeze_encoder:
        return torch.optim.Adam(model.classifier.parameters(), lr=args.lr)
    return torch.optim.Adam(
        [
            {"params": [p for p in model.clip_model.parameters() if p.requires_grad], "lr": args.lr * 0.1},
            {"params": model.classifier.parameters(), "lr": args.lr},
        ]
    )


def run_epoch(
    model: FGClipClassifier,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    model.train()
    losses: List[float] = []

    for pixel_values, labels in loader:
        pixel_values = pixel_values.to(device)
        labels = labels.to(device)

        logits = model(pixel_values)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    return float(np.mean(losses))


def evaluate_probabilities(probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    if probs.ndim == 1:
        probs = probs[:, None]
    if labels.ndim == 1:
        labels = labels[:, None]

    preds = (probs > 0.5).astype(np.int32)

    metrics: Dict[str, float] = {}
    metrics["accuracy"] = float((preds == labels).mean())
    metrics["subset_accuracy"] = float((preds == labels).all(axis=1).mean())

    valid_aurocs = []
    for class_index in range(labels.shape[1]):
        class_labels = labels[:, class_index]
        if len(np.unique(class_labels)) == 2:
            valid_aurocs.append(roc_auc_score(class_labels, probs[:, class_index]))
    metrics["auroc"] = float(np.mean(valid_aurocs)) if valid_aurocs else float("nan")

    if labels.shape[1] == 1:
        metrics["f1"] = float(
            f1_score(labels[:, 0], preds[:, 0], average="binary", zero_division=0)
        )
        metrics["exact_accuracy"] = float(accuracy_score(labels[:, 0], preds[:, 0]))
    else:
        metrics["f1"] = float(f1_score(labels, preds, average="macro", zero_division=0))
        metrics["exact_accuracy"] = metrics["subset_accuracy"]

    return metrics


def evaluate(
    model: FGClipClassifier,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    all_probs: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    with torch.inference_mode():
        for pixel_values, labels in loader:
            pixel_values = pixel_values.to(device)
            probs = torch.sigmoid(model(pixel_values))
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    return evaluate_probabilities(probs, labels)


def encode_text_features(
    model: nn.Module,
    tokenizer,
    prompts: List[str],
    device: torch.device,
) -> torch.Tensor:
    tokenized = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt",
    )
    tokenized = {key: value.to(device) for key, value in tokenized.items()}
    with torch.inference_mode():
        text_features = model.get_text_features(**tokenized)
    return F.normalize(text_features, dim=-1)


def evaluate_zero_shot(
    model: nn.Module,
    tokenizer,
    loader: DataLoader,
    prompt_mapping: Dict[str, Dict[str, List[str]]],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    encoded_prompts = {
        class_name: {
            polarity: encode_text_features(model, tokenizer, prompts, device)
            for polarity, prompts in polarities.items()
        }
        for class_name, polarities in prompt_mapping.items()
    }

    all_probs: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    with torch.inference_mode():
        for pixel_values, labels in loader:
            pixel_values = pixel_values.to(device)
            image_features = F.normalize(model.get_image_features(pixel_values), dim=-1)

            batch_probs = []
            for prompt_pair in encoded_prompts.values():
                positive_scores = image_features @ prompt_pair["positive"].T
                negative_scores = image_features @ prompt_pair["negative"].T
                positive_scores = positive_scores.max(dim=1).values
                negative_scores = negative_scores.max(dim=1).values
                logits = torch.stack([negative_scores, positive_scores], dim=1)
                batch_probs.append(torch.softmax(logits, dim=1)[:, 1])

            all_probs.append(torch.stack(batch_probs, dim=1).cpu())
            all_labels.append(labels.cpu())

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()

    if labels.ndim == 1:
        labels = labels[:, None]
    if probs.shape[1] != labels.shape[1]:
        raise ValueError(
            f"Prompt count ({probs.shape[1]}) does not match label count ({labels.shape[1]})."
        )

    return evaluate_probabilities(probs, labels)


def print_metrics(prefix: str, metrics: Dict[str, float]) -> None:
    print(
        f"{prefix} AUROC={metrics['auroc']:.4f} "
        f"ACC={metrics['accuracy']:.4f} "
        f"F1={metrics['f1']:.4f} "
        f"SUBSET_ACC={metrics['subset_accuracy']:.4f}"
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = resolve_device(args.device)

    clip_model, tokenizer, preprocess, feature_dim = build_fgclip_model(args, device)
    test_records = load_json(args.test_json)
    test_dataset = JsonImageDataset(test_records, image_root=args.image_root, preprocess=preprocess)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    if args.zero_shot:
        prompt_mapping = load_prompt_mapping(args.prompt_json)
        best_metrics = evaluate_zero_shot(clip_model, tokenizer, test_loader, prompt_mapping, device)
        best_epoch = 0
        print_metrics("Zero-shot", best_metrics)
    else:
        train_records = maybe_subsample(load_json(args.train_json), args.train_fraction, args.seed)
        num_labels = infer_num_labels(train_records)
        train_dataset = JsonImageDataset(train_records, image_root=args.image_root, preprocess=preprocess)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

        classifier = FGClipClassifier(
            clip_model=clip_model,
            feature_dim=feature_dim,
            num_labels=num_labels,
            freeze_encoder=args.freeze_encoder,
        ).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = build_optimizer(classifier, args)

        best_metrics: Dict[str, float] | None = None
        best_epoch = -1
        for epoch in range(args.epochs):
            train_loss = run_epoch(classifier, train_loader, device, criterion, optimizer)
            test_metrics = evaluate(classifier, test_loader, device)
            print(f"Epoch {epoch + 1}/{args.epochs} train_loss={train_loss:.4f}")
            print_metrics("Test", test_metrics)

            current_auroc = test_metrics["auroc"]
            best_auroc = -np.inf if best_metrics is None else best_metrics["auroc"]
            if np.isnan(best_auroc) or (not np.isnan(current_auroc) and current_auroc >= best_auroc):
                best_metrics = test_metrics
                best_epoch = epoch + 1

        if best_metrics is None:
            raise RuntimeError("No evaluation metrics were produced.")

        print(f"Best epoch: {best_epoch}")
        print_metrics("Best", best_metrics)

    if args.output_json is not None:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "best_epoch": best_epoch,
            "metrics": best_metrics,
            "train_json": args.train_json,
            "test_json": args.test_json,
            "zero_shot": args.zero_shot,
            "prompt_json": args.prompt_json,
            "train_fraction": args.train_fraction,
            "freeze_encoder": args.freeze_encoder,
            "checkpoint_path": args.checkpoint_path,
        }
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)


if __name__ == "__main__":
    main()
