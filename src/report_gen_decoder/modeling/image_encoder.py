from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


@dataclass
class EncoderOutput:
    hidden_states: torch.Tensor
    attention_mask: Optional[torch.Tensor] = None


class BaseImageEncoder(nn.Module):
    output_dim: int

    def forward(self, pixel_values: torch.Tensor) -> EncoderOutput:
        raise NotImplementedError


class IdentityPatchEncoder(BaseImageEncoder):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.output_dim = input_dim

    def forward(self, pixel_values: torch.Tensor) -> EncoderOutput:
        attention_mask = torch.ones(
            pixel_values.shape[:2],
            dtype=torch.long,
            device=pixel_values.device,
        )
        return EncoderOutput(hidden_states=pixel_values, attention_mask=attention_mask)


class TorchvisionResNetEncoder(BaseImageEncoder):
    def __init__(self, backbone_name: str = "resnet50", pretrained: bool = True) -> None:
        super().__init__()
        torchvision_models = importlib.import_module("torchvision.models")
        if not backbone_name.startswith("resnet"):
            raise ValueError("TorchvisionResNetEncoder currently supports ResNet backbones only.")

        builder = getattr(torchvision_models, backbone_name)
        backbone = self._build_backbone(builder, pretrained)
        self.stem = nn.Sequential(*list(backbone.children())[:-2])
        self.output_dim = backbone.fc.in_features

    @staticmethod
    def _build_backbone(builder, pretrained: bool):
        if pretrained:
            try:
                return builder(weights="DEFAULT")
            except Exception:
                try:
                    return builder(pretrained=True)
                except TypeError:
                    return builder()
        try:
            return builder(weights=None)
        except Exception:
            try:
                return builder(pretrained=False)
            except TypeError:
                return builder()

    def forward(self, pixel_values: torch.Tensor) -> EncoderOutput:
        features = self.stem(pixel_values)
        batch_size, channels, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2).contiguous()
        attention_mask = torch.ones(
            (batch_size, height * width),
            dtype=torch.long,
            device=pixel_values.device,
        )
        return EncoderOutput(hidden_states=tokens, attention_mask=attention_mask)


class HuggingFaceImageEncoder(BaseImageEncoder):
    def __init__(self, model_name_or_path: str, pretrained: bool = True) -> None:
        super().__init__()
        if pretrained:
            self.model = AutoModel.from_pretrained(model_name_or_path)
        else:
            config = AutoConfig.from_pretrained(model_name_or_path)
            self.model = AutoModel.from_config(config)

        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("The Hugging Face image encoder must expose config.hidden_size.")
        self.output_dim = hidden_size

    def forward(self, pixel_values: torch.Tensor) -> EncoderOutput:
        outputs = self.model(pixel_values=pixel_values)
        hidden_states = getattr(outputs, "last_hidden_state", None)
        if hidden_states is None:
            pooler_output = getattr(outputs, "pooler_output", None)
            if pooler_output is None:
                raise ValueError("The Hugging Face encoder must return last_hidden_state or pooler_output.")
            hidden_states = pooler_output.unsqueeze(1)

        attention_mask = torch.ones(
            hidden_states.shape[:2],
            dtype=torch.long,
            device=hidden_states.device,
        )
        return EncoderOutput(hidden_states=hidden_states, attention_mask=attention_mask)


class MedImageInsightEncoder(BaseImageEncoder):
    def __init__(
        self,
        package_root: str,
        model_dir: str,
        vision_model_name: str,
        language_model_name: str,
        feature_type: str = "projected_patches",
        fgclip_checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        if feature_type not in {"projected_patches", "pooled_embedding"}:
            raise ValueError("MedImageInsight feature_type must be 'projected_patches' or 'pooled_embedding'.")

        MedImageInsight = _import_medimageinsight_wrapper(package_root)
        wrapper = MedImageInsight(
            model_dir=model_dir,
            vision_model_name=vision_model_name,
            language_model_name=language_model_name,
        )
        wrapper.load_model()
        _maybe_load_fgclip_visual_weights(wrapper.model, fgclip_checkpoint_path)
        self.model = wrapper.model
        self.preprocess = wrapper.preprocess
        self.feature_type = feature_type
        projection = getattr(self.model, "image_projection", None)
        if projection is None:
            raise ValueError("Unable to infer MedImageInsight output dimension.")
        self.output_dim = projection.shape[-1]

    def forward(self, pixel_values: torch.Tensor) -> EncoderOutput:
        patch_tokens, pooled_tokens = self.model.image_encoder.forward_features(pixel_values, both_avgpool=True)
        if self.feature_type == "projected_patches":
            hidden_states = patch_tokens @ self.model.image_projection
        else:
            hidden_states = (pooled_tokens @ self.model.image_projection).unsqueeze(1)
        attention_mask = torch.ones(
            hidden_states.shape[:2],
            dtype=torch.long,
            device=hidden_states.device,
        )
        return EncoderOutput(hidden_states=hidden_states, attention_mask=attention_mask)


class MedCLIPEncoder(BaseImageEncoder):
    def __init__(
        self,
        vision_backbone: str = "resnet",
        feature_mode: str = "global",
    ) -> None:
        super().__init__()
        if vision_backbone not in {"resnet", "vit"}:
            raise ValueError("MedCLIP vision_backbone must be 'resnet' or 'vit'.")
        if feature_mode not in {"global", "spatial"}:
            raise ValueError("MedCLIP feature_mode must be 'global' or 'spatial'.")

        MedCLIPModel, MedCLIPProcessor, MedCLIPVisionModel, MedCLIPVisionModelViT = _import_medclip_modules()
        vision_cls = MedCLIPVisionModel if vision_backbone == "resnet" else MedCLIPVisionModelViT
        self.model = MedCLIPModel(vision_cls=vision_cls)
        self.model.from_pretrained()
        self.vision_backbone = vision_backbone
        self.feature_mode = feature_mode
        self.output_dim = 512

    def forward(self, pixel_values: torch.Tensor) -> EncoderOutput:
        if self.feature_mode == "global":
            hidden_states = self.model.encode_image(pixel_values).unsqueeze(1)
        elif self.vision_backbone == "resnet":
            hidden_states = _extract_medclip_resnet_spatial_features(self.model, pixel_values)
        else:
            hidden_states = _extract_medclip_vit_spatial_features(self.model, pixel_values)

        attention_mask = torch.ones(
            hidden_states.shape[:2],
            dtype=torch.long,
            device=hidden_states.device,
        )
        return EncoderOutput(hidden_states=hidden_states, attention_mask=attention_mask)


def _add_package_root_to_sys_path(package_root: str) -> None:
    package_path = Path(package_root).resolve()
    import sys

    if str(package_path) not in sys.path:
        sys.path.insert(0, str(package_path))


def _import_medimageinsight_wrapper(package_root: str):
    _add_package_root_to_sys_path(package_root)
    from medimageinsightmodel import MedImageInsight  # pylint: disable=import-error

    return MedImageInsight


def _import_medclip_modules():
    from medclip import MedCLIPModel, MedCLIPProcessor, MedCLIPVisionModel, MedCLIPVisionModelViT  # pylint: disable=import-error

    return MedCLIPModel, MedCLIPProcessor, MedCLIPVisionModel, MedCLIPVisionModelViT


def _resolve_checkpoint_path(checkpoint_path: str) -> Path:
    candidate = Path(checkpoint_path)
    if candidate.is_file():
        return candidate

    if candidate.is_dir():
        for filename in ("model.safetensors", "pytorch_model.bin", "model.bin"):
            resolved = candidate / filename
            if resolved.is_file():
                return resolved

    raise FileNotFoundError(
        "Could not resolve checkpoint file from "
        f"{checkpoint_path}. Expected a checkpoint file or a directory containing model.safetensors."
    )


def _load_checkpoint_state_dict(checkpoint_path: Path) -> Dict[str, torch.Tensor]:
    if checkpoint_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - depends on runtime env
            raise ImportError(
                "Loading .safetensors checkpoints requires the safetensors package."
            ) from exc
        return load_file(str(checkpoint_path))

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            return checkpoint["model"]
        return checkpoint

    raise ValueError(f"Unsupported checkpoint payload in {checkpoint_path}")


def _remap_fgclip_visual_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    remapped_state_dict: Dict[str, torch.Tensor] = {}

    for raw_key, value in state_dict.items():
        key = raw_key[7:] if raw_key.startswith("module.") else raw_key

        if key.startswith("vision_model."):
            remapped_state_dict[f"image_encoder.{key[len('vision_model.'):]}"] = value
            continue

        if key == "visual_projection":
            remapped_state_dict["image_projection"] = value
            continue

        if key == "visual_projection.weight":
            remapped_state_dict["image_projection"] = value.transpose(0, 1)
            continue

        if key == "logit_scale":
            remapped_state_dict["logit_scale"] = value

    if "image_projection" not in remapped_state_dict:
        raise ValueError(
            "The provided FG-CLIP checkpoint does not contain a visual projection tensor. "
            "Expected `visual_projection` or `visual_projection.weight`."
        )

    if not any(key.startswith("image_encoder.") for key in remapped_state_dict):
        raise ValueError(
            "The provided FG-CLIP checkpoint does not contain any vision encoder weights. "
            "Expected keys starting with `vision_model.`."
        )

    return remapped_state_dict


def _maybe_load_fgclip_visual_weights(model: nn.Module, checkpoint_path: Optional[str]) -> None:
    if not checkpoint_path:
        return

    resolved_path = _resolve_checkpoint_path(checkpoint_path)
    raw_state_dict = _load_checkpoint_state_dict(resolved_path)
    remapped_state_dict = _remap_fgclip_visual_state_dict(raw_state_dict)

    missing_keys, unexpected_keys = model.load_state_dict(remapped_state_dict, strict=False)
    missing_visual_keys = [key for key in missing_keys if key.startswith(("image_encoder.", "image_projection"))]
    unexpected_visual_keys = [
        key for key in unexpected_keys if key.startswith(("image_encoder.", "image_projection", "logit_scale"))
    ]
    if missing_visual_keys or unexpected_visual_keys:
        raise RuntimeError(
            "Failed to align FG-CLIP visual weights with MedImageInsight wrapper. "
            f"Missing visual keys: {missing_visual_keys[:10]}. "
            f"Unexpected visual keys: {unexpected_visual_keys[:10]}."
        )

    print(
        f"[report-gen-decoder] Loaded FG-CLIP visual weights from {resolved_path}. "
        f"Applied {len(remapped_state_dict)} tensors to the MedImageInsight encoder."
    )


def _normalize_features(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _extract_medclip_resnet_spatial_features(model: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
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
    return _normalize_features(x)


def _extract_medclip_vit_spatial_features(model: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    vision_model = model.vision_model
    if pixel_values.shape[1] == 1:
        pixel_values = pixel_values.repeat((1, 3, 1, 1))

    output = vision_model.model(pixel_values)
    patch_tokens = output["last_hidden_state"][:, 1:, :]
    patch_tokens = vision_model.projection_head(patch_tokens)
    return _normalize_features(patch_tokens)


def build_medimageinsight_preprocess(
    package_root: str,
    model_dir: str,
) -> Callable:
    _add_package_root_to_sys_path(package_root)
    from MedImageInsight.ImageDataLoader import build_transforms  # pylint: disable=import-error
    from MedImageInsight.Utils.Arguments import load_opt_from_config_files  # pylint: disable=import-error

    config_path = Path(model_dir) / "config.yaml"
    opt = load_opt_from_config_files([str(config_path)])
    return build_transforms(opt, False)


def build_medclip_preprocess() -> Callable:
    _, MedCLIPProcessor, _, _ = _import_medclip_modules()
    processor = MedCLIPProcessor()

    def preprocess(image):
        inputs = processor(
            text=[""],
            images=[image],
            return_tensors="pt",
            padding=True,
            max_length=77,
            truncation=True,
        )
        return inputs["pixel_values"][0]

    return preprocess


def build_image_encoder(
    encoder_type: str,
    pretrained: bool = True,
    input_feature_dim: int = 768,
    hf_model_name_or_path: Optional[str] = None,
    medimageinsight_package_root: Optional[str] = None,
    medimageinsight_model_dir: Optional[str] = None,
    medimageinsight_vision_model_name: Optional[str] = None,
    medimageinsight_language_model_name: Optional[str] = None,
    medimageinsight_feature_type: str = "projected_patches",
    fgclip_checkpoint_path: Optional[str] = None,
    medclip_vision_backbone: str = "resnet",
    medclip_feature_mode: str = "global",
) -> BaseImageEncoder:
    if encoder_type == "identity":
        return IdentityPatchEncoder(input_dim=input_feature_dim)

    if encoder_type.startswith("resnet"):
        return TorchvisionResNetEncoder(backbone_name=encoder_type, pretrained=pretrained)

    if encoder_type == "hf_auto":
        if not hf_model_name_or_path:
            raise ValueError("hf_model_name_or_path must be set when encoder_type='hf_auto'.")
        return HuggingFaceImageEncoder(model_name_or_path=hf_model_name_or_path, pretrained=pretrained)

    if encoder_type == "medclip":
        return MedCLIPEncoder(
            vision_backbone=medclip_vision_backbone,
            feature_mode=medclip_feature_mode,
        )

    if encoder_type == "medimageinsight":
        required = [
            medimageinsight_package_root,
            medimageinsight_model_dir,
            medimageinsight_vision_model_name,
            medimageinsight_language_model_name,
        ]
        if any(value is None for value in required):
            raise ValueError("MedImageInsight encoder requires package root, model dir, vision model, and language model.")
        return MedImageInsightEncoder(
            package_root=medimageinsight_package_root,
            model_dir=medimageinsight_model_dir,
            vision_model_name=medimageinsight_vision_model_name,
            language_model_name=medimageinsight_language_model_name,
            feature_type=medimageinsight_feature_type,
            fgclip_checkpoint_path=fgclip_checkpoint_path,
        )

    raise ValueError(f"Unsupported encoder_type: {encoder_type}")
