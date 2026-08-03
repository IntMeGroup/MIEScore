import math
from typing import List

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, AutoModelForCausalLM


class Qwen3VL8BLoRARegression(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        rank: int = 64,
        lora_alpha: int = 32,
        lora_dropout: float = 0.0,
        target_modules: List[str] = None,
        num_labels: int = 3,
        precision: str = "bf16",
        gradient_checkpointing: bool = True,
        enable_lora: bool = True,  # 新增参数
    ):
        super().__init__()

        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        if precision not in dtype_map:
            raise ValueError(f"Unsupported precision: {precision}")

        # Qwen3-VL may not be registered for AutoModelForCausalLM in some
        # transformers versions; fall back to AutoModel for broader support.
        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                torch_dtype=dtype_map[precision],
                trust_remote_code=True,
            )
        except ValueError:
            base_model = AutoModel.from_pretrained(
                model_name_or_path,
                torch_dtype=dtype_map[precision],
                trust_remote_code=True,
            )

        if gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()

        if enable_lora:
            lora_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=target_modules,
            )
            self.vl_model = get_peft_model(base_model, lora_cfg)
        else:
            print("[INFO] LoRA disabled, using base model only")
            self.vl_model = base_model

        hidden_size = getattr(self.vl_model.config, "hidden_size", None)
        if hidden_size is None and hasattr(self.vl_model.config, "text_config"):
            hidden_size = getattr(self.vl_model.config.text_config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Cannot infer hidden_size from model config")

        bottleneck = max(1, int(math.ceil(hidden_size / 3)))
        self.score_head = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(bottleneck, num_labels),
        )

        self._init_score_head()

    def _init_score_head(self):
        final_linear = self.score_head[-1]
        nn.init.normal_(final_linear.weight, mean=0.0, std=0.001)
        nn.init.constant_(final_linear.bias, 0.5)

    def forward(self, input_ids, attention_mask, pixel_values=None, image_grid_thw=None):
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_hidden_states": True,
            "return_dict": True,
            "use_cache": False,
        }
        if pixel_values is not None:
            model_inputs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            model_inputs["image_grid_thw"] = image_grid_thw

        outputs = self.vl_model(**model_inputs)

        hidden_states = outputs.hidden_states[-1] if outputs.hidden_states is not None else outputs.last_hidden_state
        seq_lens = attention_mask.sum(dim=1) - 1
        seq_lens = torch.clamp(seq_lens, min=0)
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        pooled = hidden_states[batch_idx, seq_lens]

        if self.score_head[0].weight.device != pooled.device:
            self.score_head = self.score_head.to(pooled.device)
        pooled = pooled.to(self.score_head[0].weight.dtype)
        logits = self.score_head(pooled)
        return logits
