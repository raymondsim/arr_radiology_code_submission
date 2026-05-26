from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Optional

import pytorch_lightning as pl
import torch
from transformers import PreTrainedTokenizerBase

from report_gen_decoder.modeling import MultimodalReportGenerator


class ReportGenerationModule(pl.LightningModule):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        encoder_type: str = "resnet50",
        encoder_pretrained: bool = True,
        image_feature_dim: int = 768,
        d_model: int = 768,
        num_decoder_layers: int = 6,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
        stage: str = "finetune",
        freeze_image_encoder: bool = False,
        decoder_learning_rate: float = 5e-5,
        backbone_learning_rate: float = 1e-5,
        weight_decay: float = 0.01,
        max_output_length: int = 256,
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
        self.save_hyperparameters(ignore=["tokenizer"])
        self.tokenizer = tokenizer
        self.model = MultimodalReportGenerator(
            vocab_size=len(tokenizer),
            encoder_type=encoder_type,
            encoder_pretrained=encoder_pretrained,
            image_feature_dim=image_feature_dim,
            d_model=d_model,
            num_decoder_layers=num_decoder_layers,
            num_attention_heads=num_attention_heads,
            dropout=dropout,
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
        self.stage_name = stage
        self.freeze_image_encoder = freeze_image_encoder
        self.decoder_learning_rate = decoder_learning_rate
        self.backbone_learning_rate = backbone_learning_rate
        self.weight_decay = weight_decay
        self.max_output_length = max_output_length

        if self.freeze_image_encoder:
            self._set_image_encoder_trainable(False)

    @staticmethod
    def _rouge2_f1(prediction: str, reference: str) -> float:
        pred_tokens = prediction.strip().split()
        ref_tokens = reference.strip().split()
        if len(pred_tokens) < 2 or len(ref_tokens) < 2:
            return 0.0

        pred_bigrams = Counter(zip(pred_tokens, pred_tokens[1:]))
        ref_bigrams = Counter(zip(ref_tokens, ref_tokens[1:]))
        overlap = sum((pred_bigrams & ref_bigrams).values())
        if overlap == 0:
            return 0.0

        pred_total = sum(pred_bigrams.values())
        ref_total = sum(ref_bigrams.values())
        precision = overlap / max(pred_total, 1)
        recall = overlap / max(ref_total, 1)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.model(
            instruction_ids=batch["instruction_ids"],
            instruction_attention_mask=batch["instruction_attention_mask"],
            decoder_input_ids=batch["decoder_input_ids"],
            decoder_attention_mask=batch["decoder_attention_mask"],
            labels=batch.get("labels"),
            pixel_values=batch.get("pixel_values"),
            image_features=batch.get("image_features"),
            image_attention_mask=batch.get("image_attention_mask"),
        )

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        outputs = self(batch)
        loss = outputs["loss"]
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch["labels"].shape[0])
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        outputs = self(batch)
        loss = outputs["loss"]
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch["labels"].shape[0])
        self.log("epoch_num", float(self.current_epoch), prog_bar=False, on_step=False, on_epoch=True, batch_size=batch["labels"].shape[0])

        generated_ids = self.model.generate(
            instruction_ids=batch["instruction_ids"],
            instruction_attention_mask=batch["instruction_attention_mask"],
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=self.max_output_length,
            pixel_values=batch.get("pixel_values"),
            image_features=batch.get("image_features"),
            image_attention_mask=batch.get("image_attention_mask"),
        )
        predictions = self.tokenizer.batch_decode(generated_ids[:, 1:], skip_special_tokens=True)
        rouge2_scores = [
            self._rouge2_f1(prediction=prediction, reference=reference)
            for prediction, reference in zip(predictions, batch["report_texts"])
        ]
        avg_rouge2 = sum(rouge2_scores) / max(len(rouge2_scores), 1)
        self.log("val_rouge2", avg_rouge2, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch["labels"].shape[0])
        return loss

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        outputs = self(batch)
        loss = outputs["loss"]
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch["labels"].shape[0])
        return loss

    def predict_step(
        self,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> Dict[str, Any]:
        generated_ids = self.model.generate(
            instruction_ids=batch["instruction_ids"],
            instruction_attention_mask=batch["instruction_attention_mask"],
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=self.max_output_length,
            pixel_values=batch.get("pixel_values"),
            image_features=batch.get("image_features"),
            image_attention_mask=batch.get("image_attention_mask"),
        )
        generated_texts = self.tokenizer.batch_decode(generated_ids[:, 1:], skip_special_tokens=True)
        return {
            "study_ids": batch["study_ids"],
            "predictions": generated_texts,
            "references": batch["report_texts"],
        }

    def configure_optimizers(self):
        decoder_parameters = list(self.model.decoder.parameters())

        if self.freeze_image_encoder or self.hparams.encoder_type == "identity":
            optimizer = torch.optim.AdamW(
                decoder_parameters,
                lr=self.decoder_learning_rate,
                weight_decay=self.weight_decay,
            )
            return optimizer

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [p for p in self.model.image_encoder.parameters() if p.requires_grad],
                    "lr": self.backbone_learning_rate,
                },
                {
                    "params": decoder_parameters,
                    "lr": self.decoder_learning_rate,
                },
            ],
            weight_decay=self.weight_decay,
        )
        return optimizer

    def on_fit_start(self) -> None:
        if self.freeze_image_encoder:
            self._set_image_encoder_trainable(False)

    def _set_image_encoder_trainable(self, is_trainable: bool) -> None:
        for parameter in self.model.image_encoder.parameters():
            parameter.requires_grad = is_trainable
