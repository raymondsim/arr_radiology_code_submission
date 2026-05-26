from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from report_gen_decoder.dataloader import ReportDataModule, build_tokenizer, infer_feature_dim  # noqa: E402
from report_gen_decoder.lightning_module import ReportGenerationModule  # noqa: E402
from report_gen_decoder.modeling.image_encoder import build_medclip_preprocess, build_medimageinsight_preprocess  # noqa: E402


STAGE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "pretrain": {
        "epochs": 400,
        "batch_size": 2048,
        "decoder_learning_rate": 2e-5,
        "backbone_learning_rate": 0.0,
        "freeze_image_encoder": True,
        "use_instruction": False,
    },
    "finetune": {
        "epochs": 40,
        "batch_size": 512,
        "decoder_learning_rate": 5e-5,
        "backbone_learning_rate": 1e-5,
        "freeze_image_encoder": False,
        "use_instruction": True,
    },
}


def parse_devices_arg(devices: str | int) -> int | list[int] | str:
    if isinstance(devices, int):
        return devices

    raw_devices = str(devices).strip()
    if raw_devices in {"auto", "-1"}:
        return raw_devices
    if "," in raw_devices:
        return [int(device.strip()) for device in raw_devices.split(",") if device.strip()]
    return int(raw_devices)


def count_requested_devices(devices: int | list[int] | str) -> int:
    if isinstance(devices, list):
        return len(devices)
    if isinstance(devices, int):
        return devices
    if devices in {"auto", "-1"}:
        return torch.cuda.device_count() if torch.cuda.is_available() else 1
    return 1


def load_model_weights(model: torch.nn.Module, checkpoint_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    print(f"[report-gen-decoder] Initialized model weights from {checkpoint_path}")
    if missing_keys:
        print(f"[report-gen-decoder] Missing keys during init load ({len(missing_keys)}): {missing_keys}")
    if unexpected_keys:
        print(
            f"[report-gen-decoder] Unexpected keys during init load ({len(unexpected_keys)}): "
            f"{unexpected_keys}"
        )


def resolve_run_output_dir(args: argparse.Namespace) -> Path:
    if args.save_folder_name is None:
        return Path(args.default_root_dir) / args.experiment_name / args.stage

    requested_path = Path(args.save_folder_name)
    if requested_path.is_absolute() or len(requested_path.parts) > 1:
        return requested_path

    return Path(args.default_root_dir) / args.experiment_name / requested_path


def build_trainer_strategy(args: argparse.Namespace) -> Any:
    requested_devices = count_requested_devices(args.devices)
    if requested_devices <= 1:
        if isinstance(args.strategy, str) and args.strategy.startswith("ddp"):
            return "auto"
        return args.strategy
    if not isinstance(args.strategy, str) or not args.strategy.startswith("ddp"):
        return args.strategy

    strategy_kwargs: Dict[str, Any] = {}
    if args.strategy == "ddp_find_unused_parameters_false":
        strategy_kwargs["find_unused_parameters"] = False
    elif args.strategy == "ddp_find_unused_parameters_true":
        strategy_kwargs["find_unused_parameters"] = True

    if args.ddp_backend != "auto":
        strategy_kwargs["process_group_backend"] = args.ddp_backend

    return DDPStrategy(**strategy_kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a radiology report generation decoder.")
    parser.set_defaults(encoder_pretrained=True, freeze_image_encoder=None)
    parser.add_argument("--stage", choices=["pretrain", "finetune"], default="finetune")
    parser.add_argument("--train_manifest", required=True, type=str)
    parser.add_argument("--val_manifest", required=True, type=str)
    parser.add_argument("--test_manifest", type=str, default=None)
    parser.add_argument("--tokenizer_name_or_path", type=str, default="bert-base-uncased")
    parser.add_argument("--encoder_type", type=str, default="resnet50")
    parser.add_argument("--encoder_pretrained", action="store_true", dest="encoder_pretrained")
    parser.add_argument("--no_encoder_pretrained", action="store_false", dest="encoder_pretrained")
    parser.add_argument("--hf_model_name_or_path", type=str, default=None)
    parser.add_argument("--image_feature_dim", type=int, default=768)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--num_decoder_layers", type=int, default=6)
    parser.add_argument("--num_attention_heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--image_size", type=int, default=480)
    parser.add_argument("--max_input_length", type=int, default=710)
    parser.add_argument("--max_output_length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--decoder_learning_rate", type=float, default=None)
    parser.add_argument("--backbone_learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--freeze_image_encoder", action="store_true", dest="freeze_image_encoder")
    parser.add_argument("--no_freeze_image_encoder", action="store_false", dest="freeze_image_encoder")
    parser.add_argument("--num_workers", type=int, default=32)
    parser.add_argument("--persistent_workers", action="store_true")
    parser.add_argument("--no_persistent_workers", action="store_false", dest="persistent_workers")
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    parser.add_argument("--num_sanity_val_steps", type=int, default=1)
    parser.add_argument("--limit_train_batches", type=float, default=1.0)
    parser.add_argument("--limit_val_batches", type=float, default=1.0)
    parser.add_argument("--limit_test_batches", type=float, default=1.0)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--precision", type=str, default="16-mixed")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--default_root_dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    parser.add_argument("--experiment_name", type=str, default="report_gen_decoder")
    parser.add_argument(
        "--save_folder_name",
        type=str,
        default=None,
        help="Either a simple run folder name or an exact output directory path.",
    )
    parser.add_argument("--checkpoint_monitor", type=str, default="val_rouge2")
    parser.add_argument("--checkpoint_monitor_mode", choices=["min", "max"], default="max")
    parser.add_argument("--early_stopping_monitor", type=str, default="val_rouge2")
    parser.add_argument("--early_stopping_mode", choices=["min", "max"], default="max")
    parser.add_argument("--early_stopping_patience", type=int, default=5)
    parser.add_argument("--disable_early_stopping", action="store_true")
    parser.add_argument("--devices", type=str, default="1", help="Lightning devices arg, e.g. '1', '0,1,2,3', or 'auto'.")
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--strategy", type=str, default="auto")
    parser.add_argument("--ddp_backend", choices=["auto", "nccl", "gloo"], default="auto")
    parser.add_argument("--num_nodes", type=int, default=1)
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument("--feature_root", type=str, default=None)
    parser.add_argument("--init_checkpoint_path", type=str, default=None)
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--do_test", action="store_true")
    parser.add_argument("--medimageinsight_package_root", type=str, default=None)
    parser.add_argument("--medimageinsight_model_dir", type=str, default=None)
    parser.add_argument("--medimageinsight_vision_model_name", type=str, default=None)
    parser.add_argument("--medimageinsight_language_model_name", type=str, default=None)
    parser.add_argument(
        "--medimageinsight_feature_type",
        choices=["projected_patches", "pooled_embedding"],
        default="projected_patches",
    )
    parser.add_argument(
        "--fgclip_checkpoint_path",
        type=str,
        default=None,
        help=(
            "Optional FG-CLIP checkpoint directory or file. When set with encoder_type=medimageinsight, "
            "the script loads the checkpoint's vision_model and visual_projection weights into the "
            "MedImageInsight encoder before training."
        ),
    )
    parser.add_argument("--medclip_vision_backbone", choices=["resnet", "vit"], default="resnet")
    parser.add_argument("--medclip_feature_mode", choices=["global", "spatial"], default="global")
    parser.set_defaults(persistent_workers=None)
    args = parser.parse_args()

    defaults = STAGE_DEFAULTS[args.stage]
    if args.epochs is None:
        args.epochs = defaults["epochs"]
    if args.batch_size is None:
        args.batch_size = defaults["batch_size"]
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    if args.decoder_learning_rate is None:
        args.decoder_learning_rate = defaults["decoder_learning_rate"]
    if args.backbone_learning_rate is None:
        args.backbone_learning_rate = defaults["backbone_learning_rate"]
    if args.freeze_image_encoder is None:
        args.freeze_image_encoder = defaults["freeze_image_encoder"]
    if args.encoder_type == "identity":
        args.freeze_image_encoder = True

    if not torch.cuda.is_available() and args.precision == "16-mixed":
        args.precision = 32

    args.devices = parse_devices_arg(args.devices)
    requested_devices = count_requested_devices(args.devices)
    if requested_devices > 1 and args.accelerator == "auto" and torch.cuda.is_available():
        args.accelerator = "gpu"
    if requested_devices > 1 and args.strategy == "auto":
        args.strategy = "ddp_find_unused_parameters_false"

    if args.debug:
        args.epochs = 1
        args.batch_size = min(args.batch_size, 2)
        args.eval_batch_size = min(args.eval_batch_size, 2)
        args.num_workers = 0
        args.persistent_workers = False
        args.num_sanity_val_steps = 0
        args.devices = 1
        args.num_nodes = 1
        if args.strategy == "ddp_find_unused_parameters_false":
            args.strategy = "auto"
        if args.limit_train_batches == 1.0:
            args.limit_train_batches = 2
        if args.limit_val_batches == 1.0:
            args.limit_val_batches = 2
        if args.limit_test_batches == 1.0:
            args.limit_test_batches = 2
        if args.max_train_samples is None:
            args.max_train_samples = 16
        if args.max_val_samples is None:
            args.max_val_samples = 8
        if args.max_test_samples is None:
            args.max_test_samples = 8

    args.run_output_dir = str(resolve_run_output_dir(args))

    return args


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    requested_devices = count_requested_devices(args.devices)
    if requested_devices > 1 and args.accelerator == "gpu":
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
    pl.seed_everything(args.seed, workers=True)
    run_output_dir = Path(args.run_output_dir)
    run_output_dir.mkdir(parents=True, exist_ok=True)

    if args.encoder_type == "identity":
        inferred_feature_dim = infer_feature_dim(
            manifest_path=args.train_manifest,
            feature_root=args.feature_root,
        )
        if inferred_feature_dim is not None and args.image_feature_dim != inferred_feature_dim:
            print(
                "[report-gen-decoder] "
                f"Overriding image_feature_dim from {args.image_feature_dim} to inferred feature dim "
                f"{inferred_feature_dim} based on the training features."
            )
            args.image_feature_dim = inferred_feature_dim
        if args.stage == "finetune":
            print(
                "[report-gen-decoder] Finetuning with encoder_type=identity uses precomputed image features. "
                "Instruction text will be used, but the image backbone itself will remain frozen."
            )

    tokenizer = build_tokenizer(args.tokenizer_name_or_path)
    image_transform = None
    if args.feature_root is None:
        if args.encoder_type == "medimageinsight":
            required = [
                args.medimageinsight_package_root,
                args.medimageinsight_model_dir,
            ]
            if any(value is None for value in required):
                raise ValueError(
                    "Raw-image MedImageInsight finetuning requires medimageinsight_package_root and "
                    "medimageinsight_model_dir."
                )
            image_transform = build_medimageinsight_preprocess(
                package_root=args.medimageinsight_package_root,
                model_dir=args.medimageinsight_model_dir,
            )
        elif args.encoder_type == "medclip":
            image_transform = build_medclip_preprocess()
    data_module = ReportDataModule(
        tokenizer=tokenizer,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_manifest=args.test_manifest,
        stage=args.stage,
        image_size=args.image_size,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        image_root=args.image_root,
        feature_root=args.feature_root,
        image_transform=image_transform,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
    )

    model = ReportGenerationModule(
        tokenizer=tokenizer,
        encoder_type=args.encoder_type,
        encoder_pretrained=args.encoder_pretrained,
        image_feature_dim=args.image_feature_dim,
        d_model=args.d_model,
        num_decoder_layers=args.num_decoder_layers,
        num_attention_heads=args.num_attention_heads,
        dropout=args.dropout,
        stage=args.stage,
        freeze_image_encoder=args.freeze_image_encoder,
        decoder_learning_rate=args.decoder_learning_rate,
        backbone_learning_rate=args.backbone_learning_rate,
        weight_decay=args.weight_decay,
        max_output_length=args.max_output_length,
        hf_model_name_or_path=args.hf_model_name_or_path,
        medimageinsight_package_root=args.medimageinsight_package_root,
        medimageinsight_model_dir=args.medimageinsight_model_dir,
        medimageinsight_vision_model_name=args.medimageinsight_vision_model_name,
        medimageinsight_language_model_name=args.medimageinsight_language_model_name,
        medimageinsight_feature_type=args.medimageinsight_feature_type,
        fgclip_checkpoint_path=args.fgclip_checkpoint_path,
        medclip_vision_backbone=args.medclip_vision_backbone,
        medclip_feature_mode=args.medclip_feature_mode,
    )
    if args.init_checkpoint_path:
        load_model_weights(model, args.init_checkpoint_path)

    logger = TensorBoardLogger(
        save_dir=str(run_output_dir),
        name="",
        version="",
    )
    if args.stage == "pretrain":
        checkpoint_callback = ModelCheckpoint(
            dirpath=str(run_output_dir / "checkpoints"),
            monitor="epoch_num",
            mode="max",
            every_n_epochs=5,
            save_top_k=10,
            save_last=True,
            filename="{epoch:03d}",
        )
    else:
        checkpoint_callback = ModelCheckpoint(
            dirpath=str(run_output_dir / "checkpoints"),
            monitor=args.checkpoint_monitor,
            mode=args.checkpoint_monitor_mode,
            save_top_k=1,
            save_last=True,
            filename="{epoch:03d}-{val_loss:.4f}-{val_rouge2:.4f}",
        )
    callbacks = [
        checkpoint_callback,
        LearningRateMonitor(logging_interval="step"),
    ]
    if not args.disable_early_stopping:
        callbacks.append(
            EarlyStopping(
                monitor=args.early_stopping_monitor,
                mode=args.early_stopping_mode,
                patience=args.early_stopping_patience,
            )
        )

    torch.set_float32_matmul_precision('high') # [2026-04-12] Added as suggested
    trainer_strategy = build_trainer_strategy(args)

    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        strategy=trainer_strategy,
        num_nodes=args.num_nodes,
        max_epochs=args.epochs,
        accumulate_grad_batches=args.accumulate_grad_batches,
        precision=args.precision,
        default_root_dir=str(run_output_dir),
        logger=logger,
        callbacks=callbacks,
        gradient_clip_val=1.0,
        log_every_n_steps=1 if args.debug else 10,
        num_sanity_val_steps=args.num_sanity_val_steps,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        limit_test_batches=args.limit_test_batches,
    )

    trainer.fit(model=model, datamodule=data_module, ckpt_path=args.checkpoint_path)

    if args.do_test and args.test_manifest:
        trainer.test(model=model, datamodule=data_module, ckpt_path="best")


if __name__ == "__main__":
    main()
