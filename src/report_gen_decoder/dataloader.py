from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoTokenizer, PreTrainedTokenizerBase

ImageFile.LOAD_TRUNCATED_IMAGES = True


SPECIAL_IMAGE_PATH_REDIRECTS = {}


def build_tokenizer(tokenizer_name_or_path: str) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, use_fast=True)

    special_tokens: Dict[str, str] = {}
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.sep_token is not None:
            tokenizer.pad_token = tokenizer.sep_token
        else:
            special_tokens["pad_token"] = "<pad>"
    if tokenizer.bos_token is None:
        if tokenizer.cls_token is not None:
            tokenizer.bos_token = tokenizer.cls_token
        else:
            special_tokens["bos_token"] = "<bos>"
    if tokenizer.eos_token is None:
        if tokenizer.sep_token is not None:
            tokenizer.eos_token = tokenizer.sep_token
        else:
            special_tokens["eos_token"] = "<eos>"

    if special_tokens:
        tokenizer.add_special_tokens(special_tokens)

    return tokenizer


def _normalize_optional_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""

    text = str(value).strip()
    if text.lower() in {"", "none", "nan", "null"}:
        return ""
    return text


def _first_valid_text(record: Dict[str, Any], field_names: Sequence[str]) -> str:
    for field_name in field_names:
        value = _normalize_optional_text(record.get(field_name))
        if value:
            return value
    return ""


def infer_feature_dim(manifest_path: str, feature_root: Optional[str] = None) -> Optional[int]:
    manifest = Path(manifest_path)
    records = ReportGenerationDataset._load_manifest(manifest)
    resolved_feature_root = Path(feature_root) if feature_root else None

    for record in records:
        explicit_feature_path = _first_valid_text(record, ("image_feature_path", "feature_path"))
        if explicit_feature_path:
            root = resolved_feature_root if resolved_feature_root is not None else manifest.parent
            feature_path = ReportGenerationDataset._resolve_path(explicit_feature_path, root)
        elif resolved_feature_root is not None:
            image_path = _first_valid_text(record, ("image_path", "image"))
            if not image_path:
                continue
            feature_path = resolved_feature_root / f"{Path(image_path).stem}.npy"
        else:
            continue

        if not feature_path.exists():
            continue

        feature_array = np.load(feature_path, mmap_mode="r")

        if feature_array.ndim == 3 and feature_array.shape[1:] == (37, 37):
            feature_array = np.transpose(feature_array, (1, 2, 0)).reshape(-1, feature_array.shape[0])

        if feature_array.ndim == 1:
            return int(feature_array.shape[0])
        return int(feature_array.shape[-1])

    return None


def _compose_path(raw_path: str, root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "mimic":
        return root / Path(*path.parts[1:])
    return root / path


def _maybe_flatten_raddino_representation(feature_array: np.ndarray) -> np.ndarray:
    if feature_array.ndim == 3 and feature_array.shape[1:] == (37, 37):
        return np.transpose(feature_array, (1, 2, 0)).reshape(-1, feature_array.shape[0])
    return feature_array


class ReportGenerationDataset(Dataset):
    """Dataset for multimodal radiology report generation."""

    def __init__(
        self,
        manifest_path: str,
        tokenizer: PreTrainedTokenizerBase,
        stage: str,
        image_size: int = 480,
        max_input_length: int = 710,
        max_output_length: int = 256,
        image_root: Optional[str] = None,
        feature_root: Optional[str] = None,
        image_transform: Optional[Callable] = None,
        instruction_fields: Sequence[str] = ("indication", "history"),
        report_fields: Sequence[str] = ("report", "findings", "impression"),
        max_samples: Optional[int] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.tokenizer = tokenizer
        self.stage = stage
        self.image_size = image_size
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.image_root = Path(image_root) if image_root else self.manifest_path.parent
        self.feature_root = Path(feature_root) if feature_root else None
        self.instruction_fields = instruction_fields
        self.report_fields = report_fields
        self.records = self._load_manifest(self.manifest_path)
        if max_samples is not None:
            self.records = self.records[:max_samples]
        self.image_transform = image_transform or transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        self.bos_token_id = self.tokenizer.bos_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        if self.bos_token_id is None or self.eos_token_id is None:
            raise ValueError("Tokenizer must define BOS and EOS tokens.")
        build_start = time.time()
        print(
            f"[report-gen-decoder] Building dataset from {self.manifest_path} "
            f"(stage={self.stage}, records={len(self.records)})"
        )
        self.samples = self._build_samples()
        print(
            f"[report-gen-decoder] Finished dataset build for {self.manifest_path} "
            f"in {time.time() - build_start:.1f}s"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = dict(self.samples[index])
        resolved_feature_path = sample.get("resolved_feature_path")
        if resolved_feature_path is not None:
            try:
                feature_array = np.load(resolved_feature_path, allow_pickle=False, mmap_mode="r")
            except Exception as exc:
                file_size = resolved_feature_path.stat().st_size if resolved_feature_path.exists() else -1
                raise RuntimeError(
                    "Failed to load precomputed feature file "
                    f"{resolved_feature_path} for study_id={sample['study_id']} "
                    f"(size={file_size} bytes)."
                ) from exc
            
            if feature_array.ndim == 3 and feature_array.shape[1:] == (37, 37):
                feature_array = np.transpose(feature_array, (1, 2, 0)).reshape(-1, feature_array.shape[0])

            sample["image_features"] = torch.from_numpy(np.asarray(feature_array))
        else:
            resolved_image_path = sample.get("resolved_image_path")
            if resolved_image_path is None:
                raise ValueError(f"Record {sample['study_id']} is missing both image path and image feature path.")
            sample["pixel_values"] = self._load_image(resolved_image_path)

        return sample

    def _build_samples(self) -> List[Dict[str, Any]]:
        study_ids: List[str] = []
        instruction_texts: List[str] = []
        report_texts: List[str] = []
        resolved_feature_paths: List[Optional[Path]] = []
        resolved_image_paths: List[Optional[Path]] = []

        for index, record in enumerate(self.records):
            study_ids.append(self._get_study_id(record, index))
            instruction_texts.append(self._build_instruction(record))
            report_texts.append(self._build_report(record))

            resolved_feature_path = self._resolve_feature_path(record)
            resolved_feature_paths.append(resolved_feature_path)
            if resolved_feature_path is None:
                image_path = self._first_valid_text(record, ("image_path", "image"))
                if not image_path:
                    raise ValueError(
                        f"Record {study_ids[-1]} is missing both image path and image feature path."
                    )
                resolved_image_paths.append(_compose_path(image_path, self.image_root))
            else:
                resolved_image_paths.append(None)

        instruction_tokenized = self.tokenizer(
            instruction_texts,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_input_length,
        )["input_ids"]
        report_tokenized = self.tokenizer(
            report_texts,
            add_special_tokens=False,
            truncation=True,
            max_length=max(1, self.max_output_length - 1),
        )["input_ids"]

        samples: List[Dict[str, Any]] = []
        for study_id, instruction_text, report_text, instruction_ids, report_ids, feature_path, image_path in zip(
            study_ids,
            instruction_texts,
            report_texts,
            instruction_tokenized,
            report_tokenized,
            resolved_feature_paths,
            resolved_image_paths,
        ):
            samples.append(
                {
                    "study_id": study_id,
                    "instruction_text": instruction_text,
                    "report_text": report_text,
                    "instruction_ids": instruction_ids,
                    "decoder_input_ids": [self.bos_token_id] + report_ids,
                    "labels": report_ids + [self.eos_token_id],
                    "resolved_feature_path": feature_path,
                    "resolved_image_path": image_path,
                }
            )

        return samples

    @staticmethod
    def _load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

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
            raise ValueError("JSON manifest must be a list or a dict with a 'records' key.")

        raise ValueError("Manifest must be .json or .jsonl.")

    @staticmethod
    def _resolve_path(raw_path: str, root: Path) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path

        candidates = []
        if path.parts and path.parts[0] == "mimic":
            stripped_path = Path(*path.parts[1:])
            candidates.append(root / stripped_path)
        candidates.append(root / path)

        for candidate in candidates:
            if candidate.exists():
                return candidate

        return candidates[0]

    @staticmethod
    def _normalize_text(value: Any) -> str:
        return _normalize_optional_text(value)

    def _first_valid_text(self, record: Dict[str, Any], field_names: Sequence[str]) -> str:
        return _first_valid_text(record, field_names)

    def _get_study_id(self, record: Dict[str, Any], index: int) -> str:
        study_id = self._first_valid_text(record, ("study_id", "id"))
        return study_id or str(index)

    def _resolve_feature_path(self, record: Dict[str, Any]) -> Optional[Path]:
        explicit_feature_path = self._first_valid_text(record, ("image_feature_path", "feature_path"))
        if explicit_feature_path:
            feature_root = self.feature_root if self.feature_root is not None else self.manifest_path.parent
            return self._resolve_path(explicit_feature_path, feature_root)

        if self.feature_root is None:
            return None

        image_path = self._first_valid_text(record, ("image_path", "image"))
        if not image_path:
            return None

        return self.feature_root / f"{Path(image_path).stem}.npy"

    def _load_image(self, image_path: Path) -> torch.Tensor:
        redirected_path = SPECIAL_IMAGE_PATH_REDIRECTS.get(image_path)
        if redirected_path is not None and redirected_path.exists():
            image_path = redirected_path
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            return self.image_transform(image)

    def _build_instruction(self, record: Dict[str, Any]) -> str:
        if self.stage == "pretrain":
            return ""

        fragments: List[str] = []
        for field in self.instruction_fields:
            value = self._normalize_text(record.get(field))
            if value:
                fragments.append(f"{field.capitalize()}: {value}")
        return " ".join(fragments)

    def _build_report(self, record: Dict[str, Any]) -> str:
        impression = self._normalize_text(record.get("impression"))
        if impression:
            return impression

        report = self._normalize_text(record.get("report"))
        if report:
            return report

        gpt_conversation = self._extract_gpt_conversation(record)
        if gpt_conversation:
            return gpt_conversation

        sections: List[str] = []
        findings = self._normalize_text(record.get("findings"))
        impression = self._normalize_text(record.get("impression"))
        if findings:
            sections.append(f"Findings: {findings}")
        if impression:
            sections.append(f"Impression: {impression}")

        if sections:
            return " ".join(sections)

        for field in self.report_fields:
            value = self._normalize_text(record.get(field))
            if value:
                return value

        raise ValueError(
            "Each record must contain target text in 'impression', 'report', "
            "'findings', or a GPT response inside 'conversations'."
        )

    def _extract_gpt_conversation(self, record: Dict[str, Any]) -> str:
        conversations = record.get("conversations")
        if not isinstance(conversations, list):
            return ""

        for turn in conversations:
            if not isinstance(turn, dict):
                continue
            if turn.get("from") == "gpt":
                value = self._normalize_text(turn.get("value"))
                if value:
                    return value
        return ""


class ReportBatchCollator:
    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        output: Dict[str, Any] = {
            "study_ids": [sample["study_id"] for sample in batch],
            "instruction_texts": [sample["instruction_text"] for sample in batch],
            "report_texts": [sample["report_text"] for sample in batch],
        }

        output["instruction_ids"] = self._pad_1d(
            [sample["instruction_ids"] for sample in batch],
            pad_value=self.tokenizer.pad_token_id,
        )
        output["instruction_attention_mask"] = self._build_attention_mask(
            output["instruction_ids"],
            self.tokenizer.pad_token_id,
        )
        output["decoder_input_ids"] = self._pad_1d(
            [sample["decoder_input_ids"] for sample in batch],
            pad_value=self.tokenizer.pad_token_id,
        )
        output["decoder_attention_mask"] = self._build_attention_mask(
            output["decoder_input_ids"],
            self.tokenizer.pad_token_id,
        )
        output["labels"] = self._pad_1d(
            [sample["labels"] for sample in batch],
            pad_value=-100,
        )

        has_features = "image_features" in batch[0]
        if has_features:
            image_features, image_attention_mask = self._pad_feature_sequences(
                [sample["image_features"] for sample in batch]
            )
            output["image_features"] = image_features
            output["image_attention_mask"] = image_attention_mask
        else:
            output["pixel_values"] = torch.stack([sample["pixel_values"] for sample in batch], dim=0)

        return output

    @staticmethod
    def _pad_1d(sequences: List[List[int]], pad_value: int) -> torch.Tensor:
        max_length = max(len(sequence) for sequence in sequences)
        padded = torch.full((len(sequences), max_length), pad_value, dtype=torch.long)
        for row_index, sequence in enumerate(sequences):
            padded[row_index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        return padded

    @staticmethod
    def _build_attention_mask(token_ids: torch.Tensor, pad_value: int) -> torch.Tensor:
        return (token_ids != pad_value).long()

    @staticmethod
    def _pad_feature_sequences(sequences: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        max_patches = max(sequence.shape[0] for sequence in sequences)
        feature_dim = sequences[0].shape[-1]
        padded = torch.zeros((len(sequences), max_patches, feature_dim), dtype=sequences[0].dtype)
        attention_mask = torch.zeros((len(sequences), max_patches), dtype=torch.long)
        for row_index, sequence in enumerate(sequences):
            patch_count = sequence.shape[0]
            padded[row_index, :patch_count] = sequence
            attention_mask[row_index, :patch_count] = 1
        return padded, attention_mask


class ReportDataModule(pl.LightningDataModule):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        train_manifest: str,
        val_manifest: str,
        test_manifest: Optional[str] = None,
        stage: str = "finetune",
        image_size: int = 480,
        max_input_length: int = 710,
        max_output_length: int = 256,
        batch_size: int = 16,
        eval_batch_size: Optional[int] = None,
        num_workers: int = 4,
        image_root: Optional[str] = None,
        feature_root: Optional[str] = None,
        image_transform: Optional[Callable] = None,
        pin_memory: bool = True,
        persistent_workers: Optional[bool] = None,
        prefetch_factor: Optional[int] = 4,
        max_train_samples: Optional[int] = None,
        max_val_samples: Optional[int] = None,
        max_test_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.train_manifest = train_manifest
        self.val_manifest = val_manifest
        self.test_manifest = test_manifest
        self.stage_name = stage
        self.image_size = image_size
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size or batch_size
        self.num_workers = num_workers
        self.image_root = image_root
        self.feature_root = feature_root
        self.image_transform = image_transform
        self.pin_memory = pin_memory
        self.persistent_workers = (num_workers > 0) if persistent_workers is None else persistent_workers
        self.prefetch_factor = prefetch_factor if num_workers > 0 else None
        self.max_train_samples = max_train_samples
        self.max_val_samples = max_val_samples
        self.max_test_samples = max_test_samples
        self.collator = ReportBatchCollator(tokenizer)
        self.train_dataset: Optional[ReportGenerationDataset] = None
        self.val_dataset: Optional[ReportGenerationDataset] = None
        self.test_dataset: Optional[ReportGenerationDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in (None, "fit"):
            print("[report-gen-decoder] Setting up training and validation datasets...")
            self.train_dataset = ReportGenerationDataset(
                manifest_path=self.train_manifest,
                tokenizer=self.tokenizer,
                stage=self.stage_name,
                image_size=self.image_size,
                max_input_length=self.max_input_length,
                max_output_length=self.max_output_length,
                image_root=self.image_root,
                feature_root=self.feature_root,
                image_transform=self.image_transform,
                max_samples=self.max_train_samples,
            )
            self.val_dataset = ReportGenerationDataset(
                manifest_path=self.val_manifest,
                tokenizer=self.tokenizer,
                stage=self.stage_name,
                image_size=self.image_size,
                max_input_length=self.max_input_length,
                max_output_length=self.max_output_length,
                image_root=self.image_root,
                feature_root=self.feature_root,
                image_transform=self.image_transform,
                max_samples=self.max_val_samples,
            )
            print("[report-gen-decoder] Training and validation datasets are ready.")

        if self.test_manifest and stage in (None, "test", "predict"):
            print("[report-gen-decoder] Setting up test dataset...")
            self.test_dataset = ReportGenerationDataset(
                manifest_path=self.test_manifest,
                tokenizer=self.tokenizer,
                stage=self.stage_name,
                image_size=self.image_size,
                max_input_length=self.max_input_length,
                max_output_length=self.max_output_length,
                image_root=self.image_root,
                feature_root=self.feature_root,
                image_transform=self.image_transform,
                max_samples=self.max_test_samples,
            )
            print("[report-gen-decoder] Test dataset is ready.")

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("Data module has not been set up for training.")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
            collate_fn=self.collator,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Data module has not been set up for validation.")
        return DataLoader(
            self.val_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
            collate_fn=self.collator,
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("Data module has not been set up for testing.")
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
            collate_fn=self.collator,
        )
