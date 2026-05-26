from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_sinusoidal_positions(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    positions = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(length, dim, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)
    return pe.unsqueeze(0)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm_1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_mask: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm_1(hidden_states)
        attn_output, _ = self.self_attn(
            hidden_states,
            hidden_states,
            hidden_states,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        hidden_states = residual + attn_output
        hidden_states = hidden_states + self.mlp(self.norm_2(hidden_states))
        return hidden_states


class ReportDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        image_feature_dim: int,
        d_model: int = 768,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.image_projection = nn.Linear(image_feature_dim, d_model)
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.modality_embedding = nn.Embedding(3, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [DecoderBlock(d_model=d_model, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        image_features: torch.Tensor,
        image_attention_mask: torch.Tensor,
        instruction_ids: torch.Tensor,
        instruction_attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        batch_size, image_length, _ = image_features.shape
        instruction_length = instruction_ids.shape[1]
        report_length = decoder_input_ids.shape[1]
        total_length = image_length + instruction_length + report_length

        if image_features.shape[-1] != self.image_projection.in_features:
            raise ValueError(
                "Input feature dimension does not match decoder image projection: "
                f"got {image_features.shape[-1]}, expected {self.image_projection.in_features}. "
                "If you switched to precomputed features, make sure image_feature_dim matches the "
                "saved representation dimension or let train.py infer it from the feature files."
            )

        image_features = image_features.to(dtype=self.image_projection.weight.dtype)
        image_tokens = self.image_projection(image_features)
        instruction_tokens = self.token_embedding(instruction_ids)
        report_tokens = self.token_embedding(decoder_input_ids)

        modality_ids = torch.cat(
            [
                torch.zeros((batch_size, image_length), dtype=torch.long, device=image_features.device),
                torch.ones((batch_size, instruction_length), dtype=torch.long, device=image_features.device),
                torch.full((batch_size, report_length), 2, dtype=torch.long, device=image_features.device),
            ],
            dim=1,
        )
        position_embeddings = build_sinusoidal_positions(
            length=total_length,
            dim=self.d_model,
            device=image_features.device,
            dtype=image_tokens.dtype,
        )

        hidden_states = torch.cat([image_tokens, instruction_tokens, report_tokens], dim=1)
        hidden_states = hidden_states + position_embeddings + self.modality_embedding(modality_ids)
        hidden_states = self.dropout(hidden_states)

        key_padding_mask = torch.cat(
            [
                image_attention_mask == 0,
                instruction_attention_mask == 0,
                decoder_attention_mask == 0,
            ],
            dim=1,
        )
        attn_mask = self._build_prefix_lm_mask(
            image_length=image_length,
            instruction_length=instruction_length,
            report_length=report_length,
            device=image_features.device,
            dtype=image_tokens.dtype,
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
            )

        hidden_states = self.final_norm(hidden_states)
        report_hidden_states = hidden_states[:, image_length + instruction_length :, :]
        logits = self.lm_head(report_hidden_states)

        outputs = {"logits": logits}
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
            )
            outputs["loss"] = loss

        return outputs

    @staticmethod
    def _build_prefix_lm_mask(
        image_length: int,
        instruction_length: int,
        report_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        prefix_length = image_length + instruction_length
        total_length = prefix_length + report_length
        mask = torch.full((total_length, total_length), float("-inf"), device=device, dtype=dtype)

        mask[:prefix_length, :prefix_length] = 0
        mask[prefix_length:, :prefix_length] = 0

        causal = torch.triu(
            torch.full((report_length, report_length), float("-inf"), device=device, dtype=dtype),
            diagonal=1,
        )
        mask[prefix_length:, prefix_length:] = causal
        return mask
