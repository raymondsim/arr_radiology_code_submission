import os
import copy
from dataclasses import dataclass, field
import json
import logging
import pathlib
from typing import Dict, Optional, Sequence, List

import torch
import random

import glob
import transformers

from torch.utils.data import Dataset
from fgclip_sim.train.clean_clip_trainer import CLIPTrainer


import torch.distributed as dist

import copy
import os
import json
import torch
from torch.utils.data import Dataset
from torchvision.datasets.utils import download_url
from torchvision import transforms
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from torchvision.transforms.functional import InterpolationMode
from einops import rearrange

from random import choice
from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import gzip
from io import BytesIO
import base64
from torch.utils.data import  IterableDataset
import random

from fgclip_sim.model.clip_strc.fgclip import FGCLIPModel
# Load pretrained model, tokenizer, and image processor
from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig, CLIPConfig
import numpy as np

from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    set_seed,
)

import gc

import pdb
import sys

import io
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
MEDIMAGEINSIGHT_PATH = os.environ.get(
    "MEDIMAGEINSIGHT_PACKAGE_ROOT",
    str(PROJECT_ROOT / "external" / "MedImageInsights"),
)
if MEDIMAGEINSIGHT_PATH not in sys.path:
    sys.path.append(MEDIMAGEINSIGHT_PATH)
try:
    from medimageinsightmodel import MedImageInsight
except ImportError:
    MedImageInsight = None  # For static analysis, will error at runtime if not found

def read_image(image_path):
    with open(image_path, "rb") as f:
        return f.read()

def decode_base64_image(base64_str: str) -> Image.Image:
    """Decode base64 string to PIL Image and ensure RGB format.
    Args:
        base64_str: Base64 encoded image string
    Returns:
        PIL Image object in RGB format
    """
    try:
        # Remove header if present
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]

        image_bytes = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_bytes))

        # Convert grayscale (L) or grayscale with alpha (LA) to RGB
        if image.mode in ('L', 'LA'):
            image = image.convert('RGB')

        return image
    except Exception as e:
        raise ValueError(f"Failed to decode base64 image: {str(e)}")


def read_image_pil(image_path):
    img = Image.open(image_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return img

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    base_model: Optional[str] = field(default=None)
    download_root: Optional[str] = field(default=None)
    log_scale: float = 4.6052

@dataclass
class DataArguments:
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = ""
    image_aspect_ratio: str = 'square'
    image_grid_pinpoints: Optional[str] = field(default=None)
    # max_seq_length: int = 77*4-60
    # base_seq_length: int = 77
    max_seq_length: int = 77 # [2025-11-20] Modify for BioClinicalBERT
    base_seq_length: int = 77
    base_image_size: int = 224
    add_box_loss: bool = field(default=False)
    use_hard_neg: bool = field(default=False)
    add_pathology_loss: bool = field(default=False)


    

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
            "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    from_openai: bool = field(default=False)
    train_use_word_size: int = 8
    text_model_lr: Optional[float] = None


from datetime import datetime
    
def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()

    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


class LazySupervisedBboxDataset(Dataset):
    """Dataset for Stage2."""

    def __init__(self, data_path: str,
                 data_args: DataArguments,
                 img_preprocess=None,tokenizer=None):
        super(LazySupervisedBboxDataset, self).__init__()

        if data_path.endswith('.json') or data_path.endswith('.jsonl'):
            list_data_dict = json.load(open(data_path, "r", encoding="utf-8"))
        elif data_path.endswith('.txt'):
            lines = open(data_path, "r", encoding="utf-8").readlines()
            list_data_dict = []
            for line in lines:
                json_file = line.rstrip()
                list_data_dict += json.load(open(json_file, "r",encoding="utf-8"))
        else:
            json_files = glob.glob(os.path.join(data_path, '*.json'))
            list_data_dict = []
            for json_file in json_files:
                list_data_dict += json.load(open(json_file, "r",encoding="utf-8"))

            jsonl_files = glob.glob(os.path.join(data_path, '*.jsonl'))
            for jsonl_file in jsonl_files:
                list_data_dict += json.load(open(jsonl_file, "r",encoding="utf-8"))
        

        rank0_print("Formatting inputs...Skip in lazy mode")

        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.max_anns = 3
        self.max_obs = 16
        self.max_regions_per_obs = 8

        self.data_args = data_args
        self.preprocess = img_preprocess
        self.image_root = data_args.image_folder
        self.max_length = data_args.max_seq_length
        self.base_length = data_args.base_seq_length
        self.base_image_size = data_args.base_image_size
        self.add_box_loss = data_args.add_box_loss
        self.use_hard_neg = data_args.use_hard_neg
        self.add_pathology_loss = data_args.add_pathology_loss

    def _expand_observations(self, item: Dict) -> List[Dict]:
        observations = []
        if "observations" in item:
            for observation in item.get("observations", []):
                regions = []
                for region in observation.get("regions", []):
                    bbox = region.get("bbox")
                    region_name = region.get("region_name", "")
                    if bbox is None or len(bbox) < 4:
                        continue
                    regions.append(
                        {
                            "bbox": bbox,
                            "region_name": region_name,
                        }
                    )
                if regions:
                    observations.append(
                        {
                            "obs_text": observation.get("obs_text", ""),
                            "hard_negatives": observation.get("hard_negatives", []) or [],
                            "regions": regions,
                        }
                    )
            return observations

        grouped_observations = {}
        for bbox_data in item.get("bbox_info", []):
            hard_negatives = list(bbox_data.get("short_expr_negatives", {}).values())
            obs_key = (bbox_data["long_expr"], tuple(hard_negatives))
            if obs_key not in grouped_observations:
                grouped_observations[obs_key] = {
                    "obs_text": bbox_data["long_expr"],
                    "hard_negatives": hard_negatives,
                    "regions": [],
                }
                observations.append(grouped_observations[obs_key])

            grouped_observations[obs_key]["regions"].append(
                {
                    "bbox": bbox_data["bbox"],
                    "region_name": bbox_data["short_expr"],
                }
            )

        return observations

    def _expand_region_rows(self, item: Dict) -> List[Dict]:
        region_rows = []
        for observation in self._expand_observations(item):
            for region in observation["regions"]:
                region_rows.append(
                    {
                        "bbox": region["bbox"],
                        "region_name": region["region_name"],
                        "obs_text": observation["obs_text"],
                        "hard_negatives": observation["hard_negatives"],
                    }
                )
        return region_rows

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:

        item = self.list_data_dict[i]

        caption = item["caption"]
        image_path = item["f_path"]
        # image_path = image_path.replace("grit-20m/data-12m/","")
        image_name = os.path.join(self.image_root,image_path)
        
        # image = Image.open(image_name).convert("RGB")
        # image = image.resize((self.base_image_size, self.base_image_size))
        # image_tensor = self.preprocess.preprocess(image, return_tensors='pt')['pixel_values'][0]

        # image = base64.encodebytes(read_image(image_name)).decode("utf-8")
        # image = decode_base64_image(image)
        # # print(image.shape)
        # print("IMAGE HEREE")
        # print(self.preprocess)
        # print("PREPROCESS HEREE")
        # image_tensor = self.preprocess(image)

        image = read_image_pil(image_name)
        # print(type(image))
        image_tensor = self.preprocess(image)
        


        text =  torch.tensor(self.tokenizer([caption], max_length=self.max_length, padding="max_length", truncation=True).input_ids, dtype=torch.long, device=image_tensor.device)
        observations = self._expand_observations(item)
        region_rows = self._expand_region_rows(item)

        if self.add_box_loss:
            box_texts = []

            total_num = self.max_anns
            valid_num = min(len(region_rows), self.max_anns)
            boxes_template = torch.zeros((total_num, 4), device=image_tensor.device)
            width, height = image.size
            for i in range(total_num):
                if i<valid_num:
                    region_row = region_rows[i]
                    box = region_row["bbox"]
                    box_caption = random.choice([region_row["region_name"], region_row["obs_text"]])

                else:
                    # print("WARNING: not enough boxes, padding with zeros")
                    box = [0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.000000000]
                    box_caption = ""
                    

                box_tensor = torch.tensor(box[:4])
                boxes_template[i] = box_tensor

                if box[0] > box[2] or box[1] > box[3]:
                    raise ValueError("Box coordinates are invalid.")

                box_text = torch.tensor(self.tokenizer([box_caption], max_length=self.base_length, padding="max_length", truncation=True).input_ids, dtype=torch.long, device=image_tensor.device)        
                box_texts.append(box_text)


            box_texts = torch.cat(box_texts,dim=0)
            bbox_num = torch.tensor([valid_num], device=image_tensor.device)
                    
        if self.use_hard_neg:
            hard_texts = []

            width, height = image.size
            # total_num = self.max_anns
            total_num = 2
            hard_boxes = torch.zeros((total_num, 4), device=image_tensor.device)
            valid_hard = 0

            hard_region_rows = [row for row in region_rows if row["hard_negatives"]]
            for region_row in hard_region_rows[:total_num]:
                box = region_row["bbox"]
                box_caption = region_row["region_name"]
                sampled_negative = random.choice(region_row["hard_negatives"])

                box_tensor = torch.tensor(box[:4])

                if box[0] > box[2] or box[1] > box[3]:
                    raise ValueError("Box coordinates are invalid.")

                cur_texts = [box_caption, sampled_negative]
                box_text = torch.tensor(self.tokenizer(cur_texts, max_length=self.base_length, padding="max_length", truncation=True).input_ids, dtype=torch.long, device=image_tensor.device)
                hard_texts.append(box_text)

                hard_boxes[valid_hard] = box_tensor
                valid_hard = valid_hard+1


            valid_hard = torch.tensor([valid_hard], device=image_tensor.device)

            if len(hard_texts) > 0:
                hard_texts = torch.cat(hard_texts,dim=0)
            else:
                hard_texts = None

        if self.add_pathology_loss:
            path_region_infos = torch.zeros(
                (self.max_obs, self.max_regions_per_obs, 4),
                dtype=torch.float32,
                device=image_tensor.device,
            )
            path_region_nums = torch.zeros(
                (self.max_obs,),
                dtype=torch.long,
                device=image_tensor.device,
            )
            path_texts = []
            valid_obs = 0

            for observation in observations:
                if valid_obs >= self.max_obs:
                    break

                regions = observation.get("regions", [])
                if not regions:
                    continue

                kept_regions = regions[:self.max_regions_per_obs]
                for region_idx, region in enumerate(kept_regions):
                    box = region["bbox"]
                    if box[0] > box[2] or box[1] > box[3]:
                        raise ValueError("Box coordinates are invalid.")
                    path_region_infos[valid_obs, region_idx] = torch.tensor(
                        box[:4], dtype=torch.float32, device=image_tensor.device
                    )

                path_region_nums[valid_obs] = len(kept_regions)
                path_text = torch.tensor(
                    self.tokenizer(
                        [observation.get("obs_text", "")],
                        max_length=self.base_length,
                        padding="max_length",
                        truncation=True,
                    ).input_ids,
                    dtype=torch.long,
                    device=image_tensor.device,
                )
                path_texts.append(path_text)
                valid_obs += 1

            if path_texts:
                path_texts = torch.cat(path_texts, dim=0)
            else:
                path_texts = torch.zeros(
                    (0, self.base_length),
                    dtype=torch.long,
                    device=image_tensor.device,
                )

            path_obs_num = torch.tensor([valid_obs], dtype=torch.long, device=image_tensor.device)

        data_dict = {}
        data_dict['image'] = image_tensor
        data_dict['text'] = text
        data_dict['add_box_loss'] = self.add_box_loss
        data_dict['use_hard_neg'] = self.use_hard_neg
        data_dict['add_pathology_loss'] = self.add_pathology_loss

        if self.add_box_loss:
            data_dict['box_texts'] = box_texts
            data_dict['box_infos'] = boxes_template
            data_dict['box_nums'] = bbox_num
        if self.use_hard_neg:
            data_dict['hard_texts'] = hard_texts
            data_dict['hard_infos'] = hard_boxes
            data_dict['hard_nums'] = valid_hard
        if self.add_pathology_loss:
            data_dict['path_texts'] = path_texts
            data_dict['path_region_infos'] = path_region_infos
            data_dict['path_region_nums'] = path_region_nums
            data_dict['path_obs_num'] = path_obs_num
            
        return data_dict




@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        
        batch = {}
        images = [instance['image'] for instance in instances]
        batch['image'] = torch.stack(images)
        texts = [instance['text'] for instance in instances]
        batch['text_long'] = torch.cat(texts,dim=0)
        
        batch["add_box_loss"] = instances[0]["add_box_loss"]
        batch["use_hard_neg"] = instances[0]["use_hard_neg"]
        batch["add_pathology_loss"] = instances[0]["add_pathology_loss"]
        
        if batch["add_box_loss"]:
            box_texts = [instance['box_texts'] for instance in instances]
            batch['box_texts'] = torch.cat(box_texts,dim=0)
            box_infos = [instance['box_infos'] for instance in instances]
            batch['box_infos'] = torch.cat(box_infos,dim=0)
            box_nums = [instance['box_nums'] for instance in instances]
            batch['box_nums'] = torch.cat(box_nums, dim=0)
        if batch["use_hard_neg"] :
            hard_texts = []
            for instance in instances:
                if instance['hard_texts'] != None:
                    hard_texts.append(instance['hard_texts'])

            if hard_texts:
                batch['hard_texts'] = torch.cat(hard_texts,dim=0)
                hard_infos = [instance['hard_infos'] for instance in instances]
                batch['hard_infos'] = torch.cat(hard_infos,dim=0)
                hard_nums = [instance['hard_nums'] for instance in instances]
                batch['hard_nums'] = torch.cat(hard_nums, dim=0)
            else:
                batch["use_hard_neg"] = False

        if batch["add_pathology_loss"]:
            path_texts = [instance["path_texts"] for instance in instances]
            batch["path_texts"] = torch.cat(path_texts, dim=0)
            path_region_infos = [instance["path_region_infos"] for instance in instances]
            batch["path_region_infos"] = torch.stack(path_region_infos, dim=0)
            path_region_nums = [instance["path_region_nums"] for instance in instances]
            batch["path_region_nums"] = torch.stack(path_region_nums, dim=0)
            path_obs_num = [instance["path_obs_num"] for instance in instances]
            batch["path_obs_num"] = torch.cat(path_obs_num, dim=0)

        return batch

def make_supervised_data_module(data_args,img_preprocess,tokenizer) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""

    train_dataset = LazySupervisedBboxDataset(
                                data_path=data_args.data_path,
                                data_args=data_args,
                                img_preprocess=img_preprocess,tokenizer=tokenizer,)
                     
    data_collator = DataCollatorForSupervisedDataset()
    return dict(train_dataset=train_dataset,
                eval_dataset=None,
                data_collator=data_collator)


def train():
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank

    assert training_args.fp16 == False
    # NOTE Use HF-Transformers to train FG-CLIP no support FP16, the loss will be NAN

    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))

    # [2025-12-01] Modify for MedImageInsight
    # tokenizer = AutoTokenizer.from_pretrained(model_args.base_model)
    # tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")

    # image_processor = CLIPImageProcessor.from_pretrained(model_args.base_model)

    # model = FGCLIPModel.from_pretrained(model_args.model_name_or_path)
    model = FGCLIPModel.from_pretrained(model_args.model_name_or_path, ignore_mismatched_sizes=True)
    model.to(dtype=compute_dtype, device=training_args.device)

    print("After loading FGCLIP:", torch.cuda.memory_allocated() / 1024**2, "MB")

    # Integrate MedImageInsight
    medimageinsight_model_dir = os.environ.get(
        "MEDIMAGEINSIGHT_MODEL_DIR",
        str(PROJECT_ROOT / "external" / "MedImageInsights" / "model"),
    )
    medimageinsight_vision_model = os.environ.get("MEDIMAGEINSIGHT_VISION_MODEL", "vision_model.pth")
    medimageinsight_language_model = os.environ.get("MEDIMAGEINSIGHT_LANGUAGE_MODEL", "language_model.pth")
    medimageinsight = MedImageInsight(
        model_dir=medimageinsight_model_dir,
        vision_model_name=medimageinsight_vision_model,
        language_model_name=medimageinsight_language_model,
    )

    # pdb.set_trace()

    medimageinsight.load_model()

    print("After loading MedImageInsight:", torch.cuda.memory_allocated() / 1024**2, "MB")

    # pdb.set_trace()

    model.text_model = medimageinsight.model.lang_encoder
    model.vision_model = medimageinsight.model.image_encoder
    model.visual_projection = medimageinsight.model.image_projection
    model.text_projection = medimageinsight.model.lang_projection
    model.text_filip_projection = torch.nn.Linear(1024, 1024, bias=False) # Shape from medimageinsight.model.lang_projection
    pathology_proj_dim = model.text_projection.shape[-1]
    model.pathology_attention_proj = torch.nn.Linear(pathology_proj_dim, pathology_proj_dim, bias=False)

    medimageinsight_preprocess = medimageinsight.preprocess

    print("After integrating MedImageInsight:", torch.cuda.memory_allocated() / 1024**2, "MB")

    # exit(0)

    # hidden_dim = model.text_model.config.hidden_size    
    # hidden_dim = 1024

    # if not hasattr(model.text_model, "position_embedding_res"):
    #     model.text_model.position_embedding_res = torch.nn.Embedding(248, hidden_dim)
    # if not hasattr(model.text_model, "position_embedding_ori"):
    #     model.text_model.position_embedding_ori = torch.nn.Embedding(248, hidden_dim)
    # # Optionally, also add mask1 and mask2 if your code expects them:
    # # import torch
    # if not hasattr(model.text_model, "mask1"):
    #     model.text_model.mask1 = torch.zeros([248, 1])
    #     model.text_model.mask1[:20, :] = 1
    # if not hasattr(model.text_model, "mask2"):
    #     model.text_model.mask2 = torch.zeros([248, 1])
    #     model.text_model.mask2[20:, :] = 1
    
    # config = model.config
    
    # [2025-12-02] Added the following line: Change logit scale to medimageinsight logit scale
    model.logit_scale = medimageinsight.model.logit_scale

    model.logit_scale_finegraind = torch.nn.Parameter(torch.ones([]) * model.logit_scale)
    model.logit_scale_hardneg = torch.nn.Parameter(torch.ones([]) * model.logit_scale)
    model.logit_scale_pathology = torch.nn.Parameter(torch.ones([]) * model.logit_scale)

    

    # NOTE If only the second phase is trained, from_openai must be set to True
    # if training_args.from_openai:
    #     print("copy and resize")
    #     # model.resize_postion_embeding() # [2025-12-01] No need to resize position embedding for MedImageInsight
    #     model.copy_weight()
    #     print("fine")

    # pdb.set_trace()

    # def resize_positional_embedding_for_medimageinsight(lang_encoder, newsize=248, keep_len=20):
    #     # lang_encoder.positional_embedding: [orig_len, dim]
    #     pe = lang_encoder.positional_embedding.data
    #     length, dim = pe.shape
    #     pos_embedding_new = torch.zeros([newsize, dim], dtype=pe.dtype, device=pe.device)
    #     # Use your upsampling/interpolation logic, or just repeat/interpolate as needed
    #     # Here, use the same logic as your FGCLIP resize_postion_embeding
    #     for i in range(keep_len):
    #         pos_embedding_new[i] = pe[i]
    #     for i in range(length-1-keep_len):
    #         pos_embedding_new[4*i + keep_len] = pe[i + keep_len]
    #         pos_embedding_new[4*i + 1 + keep_len] = 3*pe[i + keep_len]/4 + 1*pe[i+1+keep_len]/4
    #         pos_embedding_new[4*i + 2 + keep_len] = 2*pe[i+keep_len]/4 + 2*pe[i+1+keep_len]/4
    #         pos_embedding_new[4*i + 3 + keep_len] = 1*pe[i+keep_len]/4 + 3*pe[i+1+keep_len]/4
    #     pos_embedding_new[4*length - 3*keep_len - 4] = pe[length-1]
    #     pos_embedding_new[4*length - 3*keep_len - 3] = pe[length-1] + 1*(pe[length-1] - pe[length-2])/4
    #     pos_embedding_new[4*length - 3*keep_len - 2] = pe[length-1] + 2*(pe[length-1] - pe[length-2])/4
    #     pos_embedding_new[4*length - 3*keep_len - 1] = pe[length-1] + 3*(pe[length-1] - pe[length-2])/4

    #     lang_encoder.positional_embedding = torch.nn.Parameter(pos_embedding_new)

    # # After loading MedImageInsight
    # resize_positional_embedding_for_medimageinsight(model.text_model, newsize=248)
    # model.resize_medimageinsight_positional_embedding(newsize=248)

    data_module = make_supervised_data_module(data_args=data_args,img_preprocess=medimageinsight_preprocess,tokenizer=tokenizer,)
    
    

    # NOTE Set up for two front-passes
    training_args.gradient_checkpointing_kwargs = {"use_reentrant":False}

    trainer = CLIPTrainer(model=model,
                        args=training_args,
                        **data_module)

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    
    safe_save_model_for_hf_trainer(trainer=trainer,output_dir=training_args.output_dir)




if __name__ == "__main__":
    print("I AM HEREEEE")
    train()
