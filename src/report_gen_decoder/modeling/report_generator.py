from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .decoder import ReportDecoder
from .image_encoder import build_image_encoder


class MultimodalReportGenerator(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        encoder_type: str = "resnet50",
        encoder_pretrained: bool = True,
        image_feature_dim: int = 768,
        d_model: int = 768,
        num_decoder_layers: int = 6,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
        hf_model_name_or_path: Optional[str] = None,
        medimageinsight_package_root: Optional[str] = None,
        medimageinsight_model_dir: Optional[str] = None,
        medimageinsight_vision_model_name: Optional[str] = None,
        medimageinsight_language_model_name: Optional[str] = None,
        medimageinsight_feature_type: str = "projected_patches",
        fgclip_checkpoint_path: Optional[str] = None,
        medclip_vision_backbone: str = "resnet",
        medclip_feature_mode: str = "global",
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type
        self.image_encoder = build_image_encoder(
            encoder_type=encoder_type,
            pretrained=encoder_pretrained,
            input_feature_dim=image_feature_dim,
            hf_model_name_or_path=hf_model_name_or_path,
            medimageinsight_package_root=medimageinsight_package_root,
            medimageinsight_model_dir=medimageinsight_model_dir,
            medimageinsight_vision_model_name=medimageinsight_vision_model_name,
            medimageinsight_language_model_name=medimageinsight_language_model_name,
            medimageinsight_feature_type=medimageinsight_feature_type,
            fgclip_checkpoint_path=fgclip_checkpoint_path,
            medclip_vision_backbone=medclip_vision_backbone,
            medclip_feature_mode=medclip_feature_mode,
        )
        self.decoder = ReportDecoder(
            vocab_size=vocab_size,
            image_feature_dim=self.image_encoder.output_dim,
            d_model=d_model,
            num_layers=num_decoder_layers,
            num_heads=num_attention_heads,
            dropout=dropout,
        )

    def forward(
        self,
        instruction_ids: torch.Tensor,
        instruction_attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_features: Optional[torch.Tensor] = None,
        image_attention_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if image_features is None:
            if pixel_values is None:
                raise ValueError("Either pixel_values or image_features must be provided.")
            encoder_outputs = self.image_encoder(pixel_values)
            image_features = encoder_outputs.hidden_states
            image_attention_mask = encoder_outputs.attention_mask
        elif image_attention_mask is None:
            image_attention_mask = torch.ones(
                image_features.shape[:2],
                dtype=torch.long,
                device=image_features.device,
            )

        return self.decoder(
            image_features=image_features,
            image_attention_mask=image_attention_mask,
            instruction_ids=instruction_ids,
            instruction_attention_mask=instruction_attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            labels=labels,
        )

    @torch.no_grad()
    def generate(
        self,
        instruction_ids: torch.Tensor,
        instruction_attention_mask: torch.Tensor,
        bos_token_id: int,
        eos_token_id: int,
        max_new_tokens: int,
        pixel_values: Optional[torch.Tensor] = None,
        image_features: Optional[torch.Tensor] = None,
        image_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if image_features is None:
            if pixel_values is None:
                raise ValueError("Either pixel_values or image_features must be provided.")
            encoder_outputs = self.image_encoder(pixel_values)
            image_features = encoder_outputs.hidden_states
            image_attention_mask = encoder_outputs.attention_mask
        elif image_attention_mask is None:
            image_attention_mask = torch.ones(
                image_features.shape[:2],
                dtype=torch.long,
                device=image_features.device,
            )

        batch_size = instruction_ids.shape[0]
        generated = torch.full(
            (batch_size, 1),
            bos_token_id,
            dtype=torch.long,
            device=instruction_ids.device,
        )

        finished = torch.zeros(batch_size, dtype=torch.bool, device=instruction_ids.device)
        for _ in range(max_new_tokens):
            decoder_attention_mask = torch.ones_like(generated)
            outputs = self.decoder(
                image_features=image_features,
                image_attention_mask=image_attention_mask,
                instruction_ids=instruction_ids,
                instruction_attention_mask=instruction_attention_mask,
                decoder_input_ids=generated,
                decoder_attention_mask=decoder_attention_mask,
            )
            next_token = outputs["logits"][:, -1, :].argmax(dim=-1)
            next_token = next_token.masked_fill(finished, eos_token_id)
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == eos_token_id)
            if finished.all():
                break

        return generated
