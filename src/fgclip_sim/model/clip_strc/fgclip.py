import pdb
import torch
import torch.nn as nn
import math

from transformers import CLIPConfig,AutoConfig
from typing import Any, Optional, Tuple, Union
import torch.distributed.nn as nn_dist
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
from typing import Tuple, Union
from .modeling_clip import CLIPModel, CLIPTextTransformer, CLIPVisionTransformer, CLIPOutput, CLIPAttention, CLIPMLP

import torch.distributed as dist
from torch.nn import AvgPool2d
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .configuration_clip import CLIPConfig, CLIPTextConfig, CLIPVisionConfig
from torch import nn

import math
from torchvision.ops import roi_align

def check_nan(name, tensor):
    if torch.isnan(tensor).any():
        print(f"[NaN DETECTED] in {name}")
    else:
        print(f"[OK] {name} mean={tensor.mean().item():.4f}, std={tensor.std().item():.4f}")


class FGCLIPModel(CLIPModel):
    config_class = CLIPConfig
    main_input_name = "text_long"

    def __init__(self, config):
        super(CLIPModel, self).__init__(config)

        if not isinstance(config.text_config, CLIPTextConfig):
            raise ValueError(
                "config.text_config is expected to be of type CLIPTextConfig but is of type"
                f" {type(config.text_config)}."
            )

        if not isinstance(config.vision_config, CLIPVisionConfig):
            raise ValueError(
                "config.vision_config is expected to be of type CLIPVisionConfig but is of type"
                f" {type(config.vision_config)}."
            )

        text_config = config.text_config
        vision_config = config.vision_config
        text_config.eos_token_id = 49407
        text_config.pad_token_id = 49407
        text_config.bos_token_id = 49406

        self.projection_dim = config.projection_dim
        self.text_embed_dim = text_config.hidden_size
        self.vision_embed_dim = vision_config.hidden_size

        self.text_model = CLIPTextTransformer(text_config)

        self.vision_model = CLIPVisionTransformer(vision_config)
        self.visual_projection = nn.Linear(self.vision_embed_dim, self.projection_dim, bias=False)


        self.text_projection = nn.Linear(self.text_embed_dim, self.projection_dim, bias=False)
        self.text_filip_projection = nn.Linear(self.text_embed_dim, self.projection_dim, bias=False)


        self.logit_scale = nn.Parameter(torch.tensor(self.config.logit_scale_init_value))
        self.logit_scale_finegraind = nn.Parameter(torch.tensor(self.config.logit_scale_init_value))
        self.logit_scale_hardneg = nn.Parameter(torch.tensor(self.config.logit_scale_init_value))
        self.logit_scale_pathology = nn.Parameter(torch.tensor(self.config.logit_scale_init_value))
        self.pathology_attention_proj = nn.Linear(self.projection_dim, self.projection_dim, bias=False)

 
        self.embed_dim = text_config.hidden_size
        self.world_size = 0

        # Initialize weights and apply final processing
        self.post_init()


    # def resize_postion_embeding(self, newsize=248):

    #     old_position_embedding = self.text_model.embeddings.position_embedding
    #     old_position_embedding_res = self.text_model.embeddings.position_embedding_res
    #     old_position_embedding_ori = self.text_model.embeddings.position_embedding_ori
        
    #     positional_embedding_pre = self.text_model.embeddings.position_embedding.weight.data
    
    #     length, dim = positional_embedding_pre.shape
    #     keep_len = 20
    #     posisitonal_embedding_new = torch.zeros([4*length-3*keep_len, dim], dtype=positional_embedding_pre.dtype)
    #     for i in range(keep_len):
    #         posisitonal_embedding_new[i] = positional_embedding_pre[i]
    #     for i in range(length-1-keep_len):
    #         posisitonal_embedding_new[4*i + keep_len] = positional_embedding_pre[i + keep_len]
    #         posisitonal_embedding_new[4*i + 1 + keep_len] = 3*positional_embedding_pre[i + keep_len]/4 + 1*positional_embedding_pre[i+1+keep_len]/4
    #         posisitonal_embedding_new[4*i + 2+keep_len] = 2*positional_embedding_pre[i+keep_len]/4 + 2*positional_embedding_pre[i+1+keep_len]/4
    #         posisitonal_embedding_new[4*i + 3+keep_len] = 1*positional_embedding_pre[i+keep_len]/4 + 3*positional_embedding_pre[i+1+keep_len]/4

    #     posisitonal_embedding_new[4*length -3*keep_len - 4] = positional_embedding_pre[length-1] + 0*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    #     posisitonal_embedding_new[4*length -3*keep_len - 3] = positional_embedding_pre[length-1] + 1*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    #     posisitonal_embedding_new[4*length -3*keep_len - 2] = positional_embedding_pre[length-1] + 2*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    #     posisitonal_embedding_new[4*length -3*keep_len - 1] = positional_embedding_pre[length-1] + 3*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
                
    #     positional_embedding_res = posisitonal_embedding_new.clone()

    #     self.text_model.embeddings.position_embedding_ori.weight.data = posisitonal_embedding_new
    #     self.text_model.embeddings.position_embedding_ori.num_embeddings = posisitonal_embedding_new.shape[0]
        
    #     self.text_model.embeddings.position_embedding_res.weight.data = positional_embedding_res
    #     self.text_model.embeddings.position_embedding_res.num_embeddings = positional_embedding_res.shape[0]

    #     old_position_embedding_ori_requires_grad = old_position_embedding_ori.weight.requires_grad
    #     self.text_model.embeddings.position_embedding_ori.requires_grad_(old_position_embedding_ori_requires_grad)

    #     old_position_embedding_res_requires_grad = old_position_embedding_res.weight.requires_grad
    #     self.text_model.embeddings.position_embedding_res.requires_grad_(old_position_embedding_res_requires_grad)

    def resize_medimageinsight_positional_embedding(self, newsize=248, keep_len=20):
        pe = self.text_model.positional_embedding.data
        length, dim = pe.shape
        pos_embedding_new = torch.zeros([newsize, dim], dtype=pe.dtype, device=pe.device)
        # ... (FGCLIP resizing logic here) ...
        self.text_model.positional_embedding = torch.nn.Parameter(pos_embedding_new)
        # If MedImageInsight uses split embeddings, also update those:
        if hasattr(self.text_model, "positional_embedding_ori"):
            self.text_model.positional_embedding_ori = torch.nn.Parameter(pos_embedding_new.clone())
        if hasattr(self.text_model, "positional_embedding_res"):
            self.text_model.positional_embedding_res = torch.nn.Parameter(pos_embedding_new.clone())

    def copy_weight(self,):
        with torch.no_grad():
            self.text_filip_projection.weight.data.copy_(self.text_projection.weight.data)  

    def _apply_projection(self, x: torch.Tensor, projection) -> torch.Tensor:
        if isinstance(projection, (torch.nn.Parameter, torch.Tensor)):
            return x @ projection
        return projection(x)

    def get_image_features(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> torch.FloatTensor:

        # Use CLIP model's config for some fields (if specified) instead of those of vision & text components.
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if hasattr(self.vision_model, "forward_features"):
            vision_outputs = self.vision_model.forward_features(pixel_values, both_avgpool=True)
            pooled_output = vision_outputs[1]
        else:
            vision_outputs = self.vision_model(
                pixel_values=pixel_values,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            pooled_output = vision_outputs[1]

        image_features = self._apply_projection(pooled_output, self.visual_projection)

        # vision_outputs = self.vision_model(
        #     pixel_values=pixel_values,
        #     output_attentions=output_attentions,
        #     output_hidden_states=output_hidden_states,
        #     return_dict=return_dict,
        # )

        # pooled_output = vision_outputs[1]  # pooled_output
        # image_features = self.visual_projection(pooled_output)

        return image_features
    
    def get_image_box_roi_features(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        box_info=None,
    ) -> torch.FloatTensor:


        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=return_dict
        )

        bs = pixel_values.shape[0]
        length = vision_outputs[0].shape[1]-1
        h = int(math.sqrt(length))
        w = h

        feature_map = vision_outputs.hidden_states[-2]#[:, 1:, :]
        feature_map = self.forward_without_attn(feature_map)[:, 1:]

        feature_map = self.vision_model.post_layernorm(feature_map)
        feature_map = self._apply_projection(feature_map, self.visual_projection)

        feature_map = feature_map.view(bs, h, w, -1).permute(0, 3, 1, 2)
        x_rois = roi_align(feature_map.type(torch.float32),box_info, (1, 1), 1.0, -1, True)[..., 0, 0]

        # x_rois = x_rois / x_rois.norm(p=2, dim=-1, keepdim=True)

        return x_rois

    def get_text_features(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        walk_short_pos: Optional[bool] = True,
        use_bbox: Optional[bool] = False
    ) -> torch.FloatTensor:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        pos_flag = walk_short_pos or use_bbox

        text_outputs = self.text_model(input_ids)

        pooled_output = text_outputs["last_hidden_state"]
        text_features = pooled_output[torch.arange(pooled_output.size(0)), input_ids.argmax(dim=-1)]
        text_features = self._apply_projection(text_features, self.text_projection)
        # text_features = self.text_filip_projection(text_features) # [2025-12-03] Change to medimageinsight, this one could be either text_filip_projection() or text_projection() ?
        # text_features = self.text_projection(text_features)
        # text_features = text_features / text_features.norm(dim=-1, keepdim=True)


        # text_outputs = self.text_model(
        #     input_ids=input_ids,
        #     attention_mask=attention_mask,
        #     position_ids=position_ids,
        #     output_attentions=output_attentions,
        #     output_hidden_states=output_hidden_states,
        #     return_dict=return_dict,
        #     walk_short_pos=pos_flag,
        # )
        # pooled_output = text_outputs[1]

        # if walk_short_pos:
        #     text_features = self.text_projection(pooled_output)
        # else:
        #     text_features = self.text_filip_projection(pooled_output)           

        return text_features

    @staticmethod
    def _denormalize_boxes(normed_boxes, x):
        h, w = x.shape[-2:]
        denormed_boxes = []
        # print("normed_boxes, ", normed_boxes.shape)
        for boxes in normed_boxes:
            # print("boxes, ", boxes)
            new_boxes = boxes.clone()   # FIXME: do not change the value in normed_boxes!
            new_boxes[:, [0, 2]] *= w
            new_boxes[:, [1, 3]] *= h
            denormed_boxes.append(new_boxes.type(torch.float32))
        return denormed_boxes

    def forward_without_attn(self, x):
        # get last layer 
        residual = x
        x = self.vision_model.encoder.layers[-1].layer_norm1(x)

        x = F.linear(input=x, weight=self.vision_model.encoder.layers[-1].self_attn.v_proj.weight, bias=self.vision_model.encoder.layers[-1].self_attn.v_proj.bias)
        x = self.vision_model.encoder.layers[-1].self_attn.out_proj(x)
        x = residual+x

        residual = x
        x = self.vision_model.encoder.layers[-1].layer_norm2(x)
        x = self.vision_model.encoder.layers[-1].mlp(x)
        x = residual + x

        return x

    def forward_without_attn_davit(self, x, size):
        # Get the last block (e.g., last MySequential in self.blocks)
        last_block = self.vision_model.blocks[-1][0]  # [0] for the MySequential inside ModuleList
        # Get the spatial and channel blocks
        spatial_block = last_block.spatial_block
        channel_block = last_block.channel_block

        # Apply only the MLP/feed-forward part and normalization for both blocks
        # (skip conv1, attention, conv2)
        # x: [B, N, C], size: (H, W)
        # Spatial block FFN
        # x_spatial = spatial_block.ffn(x, size)
        # # Channel block FFN
        # x_channel = channel_block.ffn(x, size)
        # # Optionally, you can sum or concatenate these, depending on your use case
        # # Here, we sum them (as a simple example)
        # x = x_spatial + x_channel

        x_spatial = spatial_block.ffn(x, size)
        if isinstance(x_spatial, tuple):
            x_spatial = x_spatial[0]
        x_channel = channel_block.ffn(x, size)
        if isinstance(x_channel, tuple):
            x_channel = x_channel[0]

        # Final normalization
        x = self.vision_model.norms(x)
        return x

    def get_image_dense_features(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        box_info=None,
    ) -> torch.FloatTensor:

        # Use CLIP model's config for some fields (if specified) instead of those of vision & text components.
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=return_dict,
        )


        bs = pixel_values.shape[0]
        length = vision_outputs[0].shape[1]-1
        h = int(math.sqrt(length))
        w = h

        feature_map = vision_outputs.hidden_states[-2]#[:, 1:, :]
        feature_map = self.forward_without_attn(feature_map)[:, 1:]

        feature_map = self.vision_model.post_layernorm(feature_map)
        feature_map = self._apply_projection(feature_map, self.visual_projection)

        return feature_map

    def forward(
        self,
        text_short: Optional[torch.LongTensor] = None,
        text_long: Optional[torch.LongTensor] = None,
        image: Optional[torch.FloatTensor] = None,
        box_infos: Optional[torch.FloatTensor] = None,
        box_texts: Optional[torch.LongTensor] = None,
        box_nums: Optional[torch.LongTensor] = None,
        hard_infos: Optional[torch.FloatTensor] = None,
        hard_texts: Optional[torch.LongTensor] = None,
        hard_nums: Optional[torch.LongTensor] = None,
        path_texts: Optional[torch.LongTensor] = None,
        path_region_infos: Optional[torch.FloatTensor] = None,
        path_region_nums: Optional[torch.LongTensor] = None,
        path_obs_num: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        return_loss: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        add_box_loss: bool = False,
        use_hard_neg: bool = False,
        add_pathology_loss: bool = False,
    ) -> Union[Tuple, CLIPOutput]:

        # Use CLIP model's config for some fields (if specified) instead of those of vision & text components.
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict


        rank = dist.get_rank()
         
        # vision_outputs = self.vision_model(
        #         pixel_values=image,
        #         output_attentions=output_attentions,
        #         output_hidden_states=True,
        #         return_dict=return_dict,
        # )

        if hasattr(self.vision_model, "forward_features"):
            vision_outputs = self.vision_model.forward_features(image, both_avgpool=True)
        else:
            vision_outputs = self.vision_model(
                pixel_values=image,
                output_attentions=output_attentions,
                output_hidden_states=True,
                return_dict=return_dict,
            )


        # long_text_outputs = self.text_model(
        #         input_ids=text_long,
        #         attention_mask=attention_mask,
        #         position_ids=position_ids,
        #         output_attentions=output_attentions,
        #         output_hidden_states=output_hidden_states,
        #         return_dict=return_dict,
        #     )
        # pdb.set_trace()
        long_text_outputs = self.text_model(text_long)

        # pdb.set_trace()

        long_text_embeds = long_text_outputs["last_hidden_state"]
        long_text_embeds = long_text_embeds[torch.arange(long_text_embeds.size(0)), text_long.argmax(dim=-1)]
        long_text_embeds = self._apply_projection(long_text_embeds, self.text_projection)
        long_text_embeds = long_text_embeds / long_text_embeds.norm(dim=-1, keepdim=True)

        image_embeds = vision_outputs[1] # shape: [bs, 2048], pooled results
        image_embeds = self._apply_projection(image_embeds, self.visual_projection)
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)

        # long_text_embeds = long_text_outputs[1]
        # long_text_embeds = self.text_filip_projection(long_text_embeds)
        # long_text_embeds = long_text_embeds / long_text_embeds.norm(p=2, dim=-1, keepdim=True)

        # short_text_embeds = short_text_outputs[1]
        # short_text_embeds = self.text_projection(short_text_embeds)
        # short_text_embeds = short_text_embeds / short_text_embeds.norm(p=2, dim=-1, keepdim=True)

        # image_embeds = vision_outputs[1]
        # image_embeds = self.visual_projection(image_embeds)
        # image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)

        # pdb.set_trace()

        loss_itcl, loss_itcs = self.clip_loss(image_embeds, long_text_embeds, None, rank, image)

        if loss_itcl is not None:
            loss = loss_itcl
        else:
            raise ValueError("Global caption alignment requires long_text_embeds.")
        
        

        if add_box_loss or use_hard_neg or add_pathology_loss:
            # feature_map = vision_outputs.hidden_states[1] # Get feature map
            feature_map = vision_outputs[0] # [2025-12-02 FG-CLIP uses second last layer output as feature map, we take last one instead] 
            feature_map = self.forward_without_attn_davit(feature_map, (15,15))[:, :]
            # feature_map = self.vision_model.post_layernorm(feature_map)
            feature_map = self.vision_model.norms(feature_map)
            # feature_map = self.visual_projection(feature_map)
            feature_map = self._apply_projection(feature_map, self.visual_projection)
            # pdb.set_trace()
            bs = image.shape[0]
            length = vision_outputs[0].shape[1] # No need -1 because CLS tokens not in there
            h = int(math.sqrt(length))
            w = h
            feature_map = feature_map.view(bs, h, w, -1).permute(0, 3, 1, 2)

        if add_box_loss:

            box_size = box_infos.shape[-1]
            # pdb.set_trace()
            # The following two lines help for one to one sample
            box_infos[..., [0,2]] /= 512
            box_infos[..., [1,3]] /= 512
            # pdb.set_trace()
            box_infos = box_infos.reshape(bs, -1, box_size)
            original_bboxes = self._denormalize_boxes(box_infos, feature_map)
            # pdb.set_trace()
            # check_nan("original_bboxes", original_bboxes)
            x_rois = roi_align(feature_map.type(torch.float32), original_bboxes, (1, 1), 1.0, -1, True)[..., 0, 0]

            # pdb.set_trace()
            # check_nan("x_rois", x_rois)
            bbox_vision_outputs = x_rois.type(torch.bfloat16)
            # check_nan("bbox_vision_outputs (bfloat16)", bbox_vision_outputs)

            # pdb.set_trace() 

            bbox_text_outputs = self.text_model(box_texts)
            bbox_text_embeds = bbox_text_outputs["last_hidden_state"]
            bbox_text_embeds = bbox_text_embeds[torch.arange(bbox_text_embeds.size(0)), box_texts.argmax(dim=-1)]
            # bbox_text_embeds = self.text_projection(bbox_text_embeds)
            bbox_text_embeds = self._apply_projection(bbox_text_embeds, self.text_projection)
            bbox_text_embeds = bbox_text_embeds / bbox_text_embeds.norm(dim=-1, keepdim=True)

            bbox_image_embeds = bbox_vision_outputs
            bbox_image_embeds = bbox_image_embeds / bbox_image_embeds.norm(p=2, dim=-1, keepdim=True)

            # bbox_text_outputs = self.text_model(
            #         input_ids=box_texts,
            #         attention_mask=attention_mask,
            #         position_ids=position_ids,
            #         output_attentions=output_attentions,
            #         output_hidden_states=output_hidden_states,
            #         return_dict=return_dict,
            #         walk_short_pos=True,
            #     )
            # bbox_text_embeds = bbox_text_outputs[1]
            # bbox_text_embeds = self.text_projection(bbox_text_embeds)
            # bbox_text_embeds = bbox_text_embeds / bbox_text_embeds.norm(p=2, dim=-1, keepdim=True)
            # bbox_image_embeds = bbox_vision_outputs
            # bbox_image_embeds = bbox_image_embeds / bbox_image_embeds.norm(p=2, dim=-1, keepdim=True)   

            # valid_mask = torch.arange(bbox_image_embeds.shape[0], device=box_nums.device) < box_nums.repeat_interleave(3)
            # bbox_image_embeds = bbox_image_embeds[valid_mask]
            # bbox_text_embeds = bbox_text_embeds[valid_mask]

            

            # now normalize
            # bbox_image_embeds = bbox_image_embeds / bbox_image_embeds.norm(p=2, dim=-1, keepdim=True)
            # bbox_text_embeds  = bbox_text_embeds / bbox_text_embeds.norm(p=2, dim=-1, keepdim=True)


            # pdb.set_trace()
            
        if use_hard_neg:
            box_size = hard_infos.shape[-1]
            hard_infos = hard_infos.reshape(bs, -1, box_size)
           
            original_bboxes = self._denormalize_boxes(hard_infos, feature_map)
            x_rois = roi_align(feature_map.type(torch.float32), original_bboxes, (1, 1), 1.0, -1, True)[..., 0, 0]

            hard_bbox_image_embeds = x_rois.type(torch.bfloat16)
            hard_bbox_image_embeds = hard_bbox_image_embeds / hard_bbox_image_embeds.norm(p=2, dim=-1, keepdim=True)

            # hard_bbox_text_outputs = self.text_model(
            #         input_ids=hard_texts,
            #         attention_mask=attention_mask,
            #         position_ids=position_ids,
            #         output_attentions=output_attentions,
            #         output_hidden_states=output_hidden_states,
            #         return_dict=return_dict,
            #         walk_short_pos=True,
            #     )
            hard_bbox_text_outputs = self.text_model(hard_texts)
            hard_bbox_text_embeds = hard_bbox_text_outputs["last_hidden_state"]
            # hard_bbox_text_embeds = hard_bbox_text_outputs[1]
            # hard_bbox_text_embeds = self.text_projection(hard_bbox_text_embeds)
            hard_bbox_text_embeds = hard_bbox_text_embeds[torch.arange(hard_bbox_text_embeds.size(0)), hard_texts.argmax(dim=-1)]
            hard_bbox_text_embeds = self._apply_projection(hard_bbox_text_embeds, self.text_projection)
            hard_bbox_text_embeds = hard_bbox_text_embeds / hard_bbox_text_embeds.norm(p=2, dim=-1, keepdim=True)

        if add_pathology_loss:
            path_box_infos = path_region_infos.clone()
            max_obs = path_box_infos.shape[1]
            max_regions_per_obs = path_box_infos.shape[2]
            path_box_infos[..., [0, 2]] /= 512
            path_box_infos[..., [1, 3]] /= 512
            path_box_infos = path_box_infos.reshape(bs, -1, path_box_infos.shape[-1])
            original_path_bboxes = self._denormalize_boxes(path_box_infos, feature_map)
            path_x_rois = roi_align(feature_map.type(torch.float32), original_path_bboxes, (1, 1), 1.0, -1, True)[..., 0, 0]

            path_region_embeds = path_x_rois.to(feature_map.dtype)
            path_region_embeds = path_region_embeds / path_region_embeds.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
            path_region_embeds = path_region_embeds.view(bs, max_obs, max_regions_per_obs, -1)
            path_embed_dim = path_region_embeds.size(-1)

            if path_texts is not None and path_texts.shape[0] > 0:
                path_text_outputs = self.text_model(path_texts)
                path_text_embeds_flat = path_text_outputs["last_hidden_state"]
                path_text_embeds_flat = path_text_embeds_flat[
                    torch.arange(path_text_embeds_flat.size(0), device=path_texts.device),
                    path_texts.argmax(dim=-1),
                ]
                path_text_embeds_flat = self._apply_projection(path_text_embeds_flat, self.text_projection)
                path_text_embeds_flat = path_text_embeds_flat / path_text_embeds_flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            else:
                path_text_embeds_flat = feature_map.new_zeros((0, path_embed_dim))

            path_text_embeds = feature_map.new_zeros((bs, max_obs, path_embed_dim))
            text_cursor = 0
            for batch_idx in range(bs):
                obs_count = int(path_obs_num[batch_idx].item())
                if obs_count > 0:
                    path_text_embeds[batch_idx, :obs_count] = path_text_embeds_flat[text_cursor:text_cursor + obs_count]
                    text_cursor += obs_count

            path_visual_embed_list = []
            path_text_embed_list = []
            for batch_idx in range(bs):
                obs_count = int(path_obs_num[batch_idx].item())
                for obs_idx in range(obs_count):
                    region_count = int(path_region_nums[batch_idx, obs_idx].item())
                    if region_count <= 0:
                        continue

                    obs_region_embeds = path_region_embeds[batch_idx, obs_idx, :region_count]
                    obs_text_embed = path_text_embeds[batch_idx, obs_idx]

                    region_scores = self.pathology_attention_proj(obs_region_embeds) @ obs_text_embed
                    region_attention = torch.softmax(region_scores.float(), dim=0).to(obs_region_embeds.dtype)
                    aggregated_region = (region_attention.unsqueeze(-1) * obs_region_embeds).sum(dim=0)
                    aggregated_region = aggregated_region / aggregated_region.norm(dim=-1, keepdim=True).clamp_min(1e-6)

                    path_visual_embed_list.append(aggregated_region)
                    path_text_embed_list.append(obs_text_embed)

            if path_visual_embed_list:
                path_visual_embeds = torch.stack(path_visual_embed_list, dim=0)
                path_text_embeds_valid = torch.stack(path_text_embed_list, dim=0)
            else:
                path_visual_embeds = feature_map.new_zeros((0, path_embed_dim))
                path_text_embeds_valid = feature_map.new_zeros((0, path_embed_dim))

        

        if add_box_loss:

            box_loss_weight = 0.3
            bs = box_nums.shape[0]
            bbox_size = int(bbox_text_embeds.shape[0]/bs)
            box_weight = torch.zeros([bs, bbox_size], device=bbox_text_embeds.device)
            for i in range(bs):
                valid_count = int(box_nums[i])
                box_weight[i][:valid_count] = 1
            box_weight = box_weight.reshape(1, bbox_text_embeds.shape[0]).squeeze()
            select_index = box_weight.nonzero()
            # pdb.set_trace()
            # print("SELECT INDEX IS NAN: ", torch.isnan(select_index).any())
            bbox_text_embeds = bbox_text_embeds[select_index,:].squeeze()
            # pdb.set_trace()
            # print("TEXT EMBED IS NAN: ", torch.isnan(bbox_text_embeds).any())
            bbox_image_embeds = bbox_image_embeds[select_index,:].squeeze()
            # print("IMAGE EMBED IS NAN: ", torch.isnan(bbox_image_embeds).any())

            valid_mask = ~(torch.isnan(bbox_text_embeds).any(dim=1) |
                        torch.isnan(bbox_image_embeds).any(dim=1))

            bbox_text_embeds = bbox_text_embeds[valid_mask]
            bbox_image_embeds = bbox_image_embeds[valid_mask]

            # pdb.set_trace()

            loss_bbox_itcl= self.pairwise_contrastive_loss(bbox_image_embeds, bbox_text_embeds, bbox_image_embeds.device, self.logit_scale_finegraind)

            if torch.isnan(loss_bbox_itcl):
                print("BOX LOSS IS NAN")
                loss = loss
            else:
                # print("NOT NAN")
                loss = loss + box_loss_weight*loss_bbox_itcl

            # print("LOSS add box: ", loss_bbox_itcl.item())

        # if add_box_loss:
        #     box_loss_weight = 0.1

        #     # Compute start/end indices for each image’s boxes
        #     box_ends = torch.cumsum(box_nums, dim=0)
        #     box_starts = torch.cat([torch.zeros(1, device=box_nums.device, dtype=box_nums.dtype), box_ends[:-1]])

        #     valid_indices = []
        #     for s, e in zip(box_starts, box_ends):
        #         valid_indices.append(torch.arange(s, e, device=box_nums.device))
        #     select_index = torch.cat(valid_indices, dim=0).long()

        #     # Now just index safely
        #     bbox_text_embeds = bbox_text_embeds[select_index]
        #     bbox_image_embeds = bbox_image_embeds[select_index]

        #     loss_bbox_itcl = self.pairwise_contrastive_loss(
        #         bbox_image_embeds,
        #         bbox_text_embeds,
        #         bbox_image_embeds.device,
        #         self.logit_scale_finegraind
        #     )
        #     loss = loss + box_loss_weight * loss_bbox_itcl

            

        if use_hard_neg:
            hard_box_loss_weight = 0.3

            bs = hard_nums.shape[0]
            bbox_size = int(hard_bbox_image_embeds.shape[0]/bs)
            box_weight = torch.zeros([bs, bbox_size], device=hard_bbox_image_embeds.device)
            for i in range(bs):
                valid_count = int(hard_nums[i])
                box_weight[i][:valid_count] = 1
            box_weight = box_weight.reshape(1, hard_bbox_image_embeds.shape[0]).squeeze()
            select_index = box_weight.nonzero()
            hard_bbox_image_embeds = hard_bbox_image_embeds[select_index,:].squeeze()

            # pdb.set_trace()
            loss_bbox_hitc= self.hard_contrastive_loss(hard_bbox_image_embeds, hard_bbox_text_embeds, hard_bbox_text_embeds.device, self.logit_scale_hardneg)

            if torch.isnan(loss_bbox_hitc):
                loss = loss
            else:
                loss = loss + hard_box_loss_weight*loss_bbox_hitc

            # print("LOSS add hard neg: ", loss_bbox_hitc.item())

        if add_pathology_loss:
            pathology_loss_weight = 0.3
            loss_pathology = self.pathology_contrastive_loss(
                path_visual_embeds,
                path_text_embeds_valid,
                rank,
                image.device,
            )

            if loss_pathology is not None and not torch.isnan(loss_pathology):
                loss = loss + pathology_loss_weight * loss_pathology
        
        return CLIPOutput(
            loss=loss,
        )

    

    def clip_loss(self,image_features_long, text_features_long, text_features_short,rank,image):


        image_feat_all_long = torch.cat(nn_dist.all_gather(image_features_long), dim=0)#gather with grad

        if text_features_long is not None:
            text_feat_all_long = torch.cat(nn_dist.all_gather(text_features_long), dim=0)

        if text_features_long is not None:
            sim_i2tl = torch.matmul(image_features_long, text_feat_all_long.T)
            sim_tl2i = torch.matmul(image_feat_all_long, text_features_long.T)
            sim_tl2i = sim_tl2i.T

        if text_features_short is not None:
            text_feat_all_short = torch.cat(nn_dist.all_gather(text_features_short), dim=0)
            sim_i2ts = torch.matmul(image_features_long, text_feat_all_short.T)
            sim_ts2i = torch.matmul(image_feat_all_long, text_features_short.T)
            sim_ts2i = sim_ts2i.T

        
        if text_features_long is not None:
            sim_i2tl = self.logit_scale.exp() * sim_i2tl
            sim_tl2i = self.logit_scale.exp() * sim_tl2i

        if text_features_short is not None:
            sim_i2ts = self.logit_scale.exp() * sim_i2ts
            sim_ts2i = self.logit_scale.exp() * sim_ts2i

        
        bs = image_features_long.size(0)
        targets = torch.linspace(rank * bs,rank * bs + bs - 1, bs, dtype=torch.long).to(image.device)

        loss_itcl = None
        if text_features_long is not None:
            loss_itcl = (
                    F.cross_entropy(sim_i2tl, targets, label_smoothing=0.0)
                    + F.cross_entropy(sim_tl2i, targets, label_smoothing=0.0)
                ) / 2
        
        loss_itcs = None
        if text_features_short is not None:
            loss_itcs = (
                    F.cross_entropy(sim_i2ts, targets, label_smoothing=0.0)
                    + F.cross_entropy(sim_ts2i, targets, label_smoothing=0.0)
                ) / 2

        return loss_itcl, loss_itcs


    def pairwise_contrastive_loss(self, image_features_long, text_features_long, device, logit_scale=1.0):
        batch_size, c = image_features_long.shape
        labels = torch.eye(batch_size, device=device, dtype=torch.float)#.repeat(batch_size, 1)
        logits_per_image = logit_scale.exp() * image_features_long @ text_features_long.T
        logits_per_text = logit_scale.exp() * text_features_long @ image_features_long.T
        temp1 = F.cross_entropy(logits_per_text, labels)
        temp2 = F.cross_entropy(logits_per_image, labels)

        loss = (temp1+temp2)/2
        return loss
    
    def hard_contrastive_loss(self, image_features_long, text_features_long, device, logit_scale=1.0):
        batch_size, c = image_features_long.shape
        text_features_long = text_features_long.reshape(batch_size, 2, -1)
        labels = torch.zeros(batch_size, device=device, dtype=torch.long)#.repeat(batch_size, 1)
        predict = logit_scale.exp() * torch.einsum('bp,bdp->bd', image_features_long, text_features_long)
        loss = F.cross_entropy(predict, labels)
        return loss

    def _gather_variable_embeddings(self, embeddings):
        if not dist.is_available() or not dist.is_initialized():
            return embeddings, [embeddings.size(0)]

        world_size = dist.get_world_size()
        local_count = torch.tensor([embeddings.size(0)], device=embeddings.device, dtype=torch.long)
        gathered_counts = [torch.zeros_like(local_count) for _ in range(world_size)]
        dist.all_gather(gathered_counts, local_count)
        counts = [int(count.item()) for count in gathered_counts]
        max_count = max(counts)

        if max_count == 0:
            return embeddings.new_zeros((0, embeddings.size(-1))), counts

        padded_embeddings = embeddings.new_zeros((max_count, embeddings.size(-1)))
        if embeddings.size(0) > 0:
            padded_embeddings[:embeddings.size(0)] = embeddings

        gathered_embeddings = [torch.zeros_like(padded_embeddings) for _ in range(world_size)]
        dist.all_gather(gathered_embeddings, padded_embeddings)
        gathered_embeddings[dist.get_rank()] = padded_embeddings

        valid_embeddings = [
            tensor[:count] for tensor, count in zip(gathered_embeddings, counts) if count > 0
        ]
        if not valid_embeddings:
            return embeddings.new_zeros((0, embeddings.size(-1))), counts

        return torch.cat(valid_embeddings, dim=0), counts

    def pathology_contrastive_loss(self, image_features, text_features, rank, device):
        gathered_image_features, counts = self._gather_variable_embeddings(image_features)
        gathered_text_features, _ = self._gather_variable_embeddings(text_features)

        if sum(counts) == 0:
            return None

        local_count = image_features.size(0)
        if local_count == 0:
            return image_features.new_zeros(())

        sim_i2t = self.logit_scale_pathology.exp() * torch.matmul(image_features, gathered_text_features.T)
        sim_t2i = self.logit_scale_pathology.exp() * torch.matmul(gathered_image_features, text_features.T)
        sim_t2i = sim_t2i.T

        start_index = sum(counts[:rank])
        targets = torch.arange(start_index, start_index + local_count, device=device, dtype=torch.long)

        return (
            F.cross_entropy(sim_i2t, targets, label_smoothing=0.0)
            + F.cross_entropy(sim_t2i, targets, label_smoothing=0.0)
        ) / 2
