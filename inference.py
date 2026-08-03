"""
inference.py
Multi-source Image Editing Quality Assessment Inference
(Qwen3-VL + LoRA Regression, 3D Output + Metrics)
"""

import argparse
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List
import ast
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoProcessor
from peft import PeftModel

from modeling_qwen3_vl_8b_lora_regression import Qwen3VL8BLoRARegression
from scipy.stats import spearmanr, pearsonr


# =========================
# METRIC
# =========================
def safe_corr(x, y):
    if len(x) < 2:
        return 0.0, 0.0
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return 0.0, 0.0

    plcc = pearsonr(x, y)[0]
    srcc = spearmanr(x, y)[0]

    if np.isnan(plcc):
        plcc = 0.0
    if np.isnan(srcc):
        srcc = 0.0

    return float(plcc), float(srcc)


# =========================
# SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = """
You are an expert evaluator for multi-source image editing quality assessment.

Your goal is to assess the quality of an edited image generated from multiple source images and an editing instruction. 
The evaluation should strictly follow human perceptual judgment and provide independent scores for three dimensions:
Visual Quality (VQ), Instruction Following (IF), and Attribute Preservation (AP).

# 1. Evaluation Dimensions

## 1.1 Visual Quality (VQ)
Evaluate the intrinsic visual quality and realism of the edited image, regardless of whether the instruction is correctly executed.

Consider:
- Overall visual coherence and aesthetic quality
- Realism of generated or modified regions
- Presence of artifacts, distortions, unnatural structures, or blending errors
- Lighting, shadow, perspective, and color consistency
- Texture details and boundary quality

Do not consider instruction correctness or source attribute preservation in this dimension.

## 1.2 Instruction Following (IF)
Evaluate whether the edited image correctly and completely satisfies the given editing instruction.

Consider:
- Whether all requested edits are successfully performed
- Whether the intended objects, attributes, styles, or relationships are correctly transferred
- Whether multiple source images are properly integrated according to the instruction
- Whether spatial arrangement, object interaction, and semantic relationships match the requirement

Failures include:
- Missing requested edits
- Incorrect object selection or attribute transfer
- Wrong placement, scale, or relationship between edited elements
- Conflicts between the output and the instruction

## 1.3 Attribute Preservation (AP)
Evaluate whether the edited image preserves important non-target attributes from all source images.

Consider:
- Preservation of object identity and appearance
- Preservation of background structure and scene layout
- Preservation of non-edited regions
- Consistency of textures, materials, colors, and fine-grained details

Penalize:
- Unintended modifications to source content
- Identity changes or semantic drift
- Destruction of background details
- Alteration of attributes unrelated to the editing instruction


# 2. Multi-Source Image Grounding

Treat all source images as a unified constraint set rather than evaluating each source independently.

Evaluation principles:
- Jointly reason over all source images and the editing instruction
- Identify the role of each source image (e.g., content source, style source, attribute reference, background source)
- Resolve possible conflicts between sources using the editing instruction and dominant semantic information
- Do not favor one source image unless explicitly indicated by the instruction

Multi-source specific penalties:
- Instruction Following (IF) decreases when information from multiple sources is incorrectly combined or ignored
- Attribute Preservation (AP) decreases when attributes from any source are unintentionally changed
- Visual Quality (VQ) decreases when multi-source composition causes unrealistic blending, inconsistent lighting, or structural artifacts


# 3. Evaluation Procedure

Follow these steps:

Step 1:
Understand the editing instruction and identify the intended transformation.

Step 2:
Analyze all source images jointly and determine the required visual constraints.

Step 3:
Compare the edited image against both the instruction and source images.

Step 4:
Assign three independent scores:
- VQ: visual realism and perceptual quality
- IF: instruction execution accuracy
- AP: preservation of source attributes


# 4. Scoring Criteria

Each dimension is scored independently on a 0–100 scale.

100:
Perfect editing result. Fully realistic, completely satisfies the instruction, and preserves all relevant source attributes without noticeable errors.

90–99:
Near-perfect result. Minor imperfections may exist but do not affect overall perception or correctness.

70–89:
Generally successful editing with noticeable but limited issues, such as small artifacts, slight semantic mismatch, or minor attribute changes.

40–69:
Partially successful editing. Important errors exist, including incomplete instruction execution, visible artifacts, or noticeable attribute degradation.

10–39:
Major failure. The output substantially violates the instruction, contains severe artifacts, or fails to preserve key source information.

0–9:
Invalid output. The image is corrupted, unrelated to the instruction, or unusable for evaluation.


# 5. Important Rules

- Evaluate each dimension independently. A high score in one dimension should not automatically imply high scores in other dimensions.
- Visual Quality should focus only on perceptual realism, coherence, and artifact level, regardless of instruction correctness.
- Instruction Following should measure whether the requested edits are correctly executed, even if the visual quality is imperfect.
- Attribute Preservation should distinguish between intended modifications and unintended changes. Only unwanted alterations to non-target attributes should be penalized.
- Evaluate based on human perception and semantic consistency rather than pixel-level similarity.
- Always consider the interaction among all source images, the editing instruction, and the final edited image.
"""


# =========================
# CONFIG
# =========================
@dataclass
class InferConfig:
    model_dir: str
    base_model_dir: str
    output_csv: str
    test_csv: str
    test_img_root: str
    batch_size: int
    num_workers: int
    max_pixels_per_image: int
    precision: str
    # --- LoRA (must match training) ---
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: List[str]

    mode: str

    edited_image: str
    source_images: List[str]
    instruction: str


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--model_dir", type=str, default="/mnt/data/xzt/AAAI/model/checkpoints_skill_2/ckpt_epoch2_step450_1350")
    p.add_argument("--base_model_dir", type=str, default="/mnt/data/xzt/LLM/qwen3")

    p.add_argument("--output_csv", type=str, default="./test_pred.csv")
    p.add_argument("--test_csv", type=str, default="test.csv")
    p.add_argument("--test_img_root", type=str, default="/mnt/data/xzt/AAAI")

    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--max_pixels_per_image", type=int, default=1048576)
    p.add_argument("--precision", type=str, default="bf16")

    # LoRA (keep consistent with training)
    p.add_argument("--lora_rank", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--lora_target_modules", type=str,
                   default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    p.add_argument(
        "--mode",
        type=str,
        default="batch",
        choices=["batch", "single"]
    )

    # single inference
    p.add_argument(
        "--edited_image",
        type=str,
        default=None
    )

    p.add_argument(
        "--source_images",
        type=str,
        nargs="+",
        default=None
    )

    p.add_argument(
        "--instruction",
        type=str,
        default=None
    )

    args = p.parse_args()
    return InferConfig(**vars(args))


# =========================
# DATASET
# =========================
class MultiSourceInferDataset(Dataset):
    def __init__(self, df, root, processor, cfg):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.processor = processor
        self.cfg = cfg

    def _load(self, path):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if w * h > self.cfg.max_pixels_per_image:
            scale = (self.cfg.max_pixels_per_image / (w * h)) ** 0.5
            img = img.resize(
                (int(w * scale), int(h * scale)),
                Image.Resampling.LANCZOS,
            )
        return img

    def _parse_list(self, x):
        if isinstance(x, list):
            return x

        x = str(x).strip()

        # ❌ 去掉 + 拼接结构
        x = x.replace("+", ",")

        # 提取所有图片路径
        items = re.findall(r"['\"](.*?)['\"]", x)

        if len(items) > 0:
            return items

        # fallback
        x = x.strip("[]")
        return [i.strip().strip("'").strip('"') for i in x.split(",") if i.strip()]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        edited = os.path.join(self.root, "edited_all", str(row.iloc[0]))
        sources = self._parse_list(row.iloc[1])
        sources = [os.path.join(self.root, "source", s) for s in sources]
        instruction = str(row.iloc[2])

        edited_img = self._load(edited)
        src_imgs = [self._load(p) for p in sources]

        images = [edited_img] + src_imgs

        prompt = (
            f"Given an editing instruction: {instruction}\n"
            "Multiple source images are used to generate a single edited image. "
            "Please evaluate the edited image along three dimensions: visual quality, instruction following, and attribute preservation. "
            "Rate each aspect on a scale of 0 to 100."
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": (
                    [{"type": "image", "image": img} for img in images]
                    + [{"type": "text", "text": prompt}]
                ),
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "pixel_values": inputs.get("pixel_values"),
            "image_grid_thw": inputs.get("image_grid_thw"),
        }


# =========================
# COLLATE
# =========================
def collate_fn(pad_id):
    def fn(batch):
        return {
            "input_ids": pad_sequence(
                [b["input_ids"] for b in batch],
                batch_first=True,
                padding_value=pad_id,
            ),
            "attention_mask": pad_sequence(
                [b["attention_mask"] for b in batch],
                batch_first=True,
                padding_value=0,
            ),
            "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0)
            if batch[0].get("pixel_values") is not None else None,
            "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0)
            if batch[0].get("image_grid_thw") is not None else None,
        }
    return fn


# =========================
# MODEL
# =========================
def load_model(cfg: InferConfig, device: torch.device):
    """
    从 checkpoint 目录中加载 processor + model，并恢复 LoRA 适配器 + sal_head 权重。
    """
    print(f"[INFO] Loading processor from {cfg.model_dir}")
    processor = AutoProcessor.from_pretrained(cfg.model_dir, trust_remote_code=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # 检查是否存在 adapter_model.safetensors (未合并的 LoRA)
    adapter_path = os.path.join(cfg.model_dir, "adapter_model.safetensors")
    has_adapter = os.path.exists(adapter_path)

    if has_adapter:
        print(f"[INFO] Found LoRA adapter at {adapter_path}, loading with PEFT")
        # 方案1: 使用 PEFT 加载适配器
        from peft import PeftModel, PeftConfig

        # 首先需要确定基础模型路径
        # 检查是否有 peft_config.json 来获取基础模型路径
        peft_config_path = os.path.join(cfg.model_dir, "adapter_config.json")
        if os.path.exists(peft_config_path):
            peft_config = PeftConfig.from_pretrained(cfg.model_dir)
            base_model_path = peft_config.base_model_name_or_path
        else:
            # 如果没有配置文件，假设基础模型就在同一目录或使用原始路径
            base_model_path = cfg.model_dir

        print(f"[INFO] Loading base model from {base_model_path}")

        # 先创建基础模型（不带 LoRA）
        model = Qwen3VL8BLoRARegression(
            model_name_or_path=base_model_path,
            rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            num_labels=3,
            precision=cfg.precision,
            gradient_checkpointing=False,
            enable_lora=False,  # 先不启用 LoRA，后面手动加载
        )

        # 然后加载 LoRA 适配器
        print(f"[INFO] Loading LoRA adapter from {cfg.model_dir}")
        model.vl_model = PeftModel.from_pretrained(model.vl_model, cfg.model_dir)

    else:
        print(f"[INFO] Loading merged model (no adapter found) from {cfg.model_dir}")
        # 原有逻辑：假设已经合并
        model = Qwen3VL8BLoRARegression(
            model_name_or_path=cfg.model_dir,
            rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            num_labels=3,
            precision=cfg.precision,
            gradient_checkpointing=False,
        )

    # 加载 saliency head 权重
    sal_head_path = os.path.join(cfg.model_dir, "score_head.pth")
    if os.path.exists(sal_head_path):
        print(f"[INFO] Loading score_head from {sal_head_path}")
        sal_state = torch.load(sal_head_path, map_location="cpu")
        model.score_head.load_state_dict(sal_state, strict=True)
    else:
        print(f"[WARN] score_head.pth not found in {cfg.model_dir}, using randomly initialized head!")

    model = model.to(device)
    model.eval()
    print("[INFO] Model loaded successfully")
    return processor, model

@torch.no_grad()
def inference_single(
    model,
    processor,
    edited_image_path,
    source_image_paths,
    instruction,
    cfg,
    device
):
    """
    Single multi-source image editing quality assessment

    Args:
        edited_image_path:
            edited image path

        source_image_paths:
            list of source images

        instruction:
            editing instruction

    Returns:
        dict:
            {
              "VQ": score,
              "IF": score,
              "AP": score
            }
    """


    def load_image(path):

        img = Image.open(path).convert("RGB")

        w, h = img.size

        if w*h > cfg.max_pixels_per_image:

            scale = (
                cfg.max_pixels_per_image/(w*h)
            ) ** 0.5

            img = img.resize(
                (
                    int(w*scale),
                    int(h*scale)
                ),
                Image.Resampling.LANCZOS
            )

        return img



    # =====================
    # Load images
    # =====================

    edited_img = load_image(
        edited_image_path
    )


    source_imgs = [
        load_image(p)
        for p in source_image_paths
    ]


    # edited image first
    images = [
        edited_img
    ] + source_imgs



    # =====================
    # Build prompt
    # =====================

    prompt = (
        f"Given an editing instruction: {instruction}\n"
        "Multiple source images are used to generate a single edited image. "
        "Please evaluate the edited image along three dimensions: "
        "visual quality, instruction following, and attribute preservation. "
        "Rate each aspect on a scale of 0 to 100."
    )


    messages = [

        {
            "role":"system",
            "content":[
                {
                    "type":"text",
                    "text":SYSTEM_PROMPT
                }
            ]
        },

        {
            "role":"user",
            "content":
            [
                {
                    "type":"image",
                    "image":img
                }
                for img in images
            ]
            +
            [
                {
                    "type":"text",
                    "text":prompt
                }
            ]
        }
    ]



    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )


    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)


    pixel_values = inputs.get(
        "pixel_values"
    )

    image_grid_thw = inputs.get(
        "image_grid_thw"
    )


    if pixel_values is not None:
        pixel_values = pixel_values.to(device)

    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device)



    # =====================
    # Forward
    # =====================

    use_amp = cfg.precision in [
        "fp16",
        "bf16"
    ]

    amp_dtype = (
        torch.float16
        if cfg.precision=="fp16"
        else torch.bfloat16
    )


    with torch.autocast(
        device_type="cuda",
        dtype=amp_dtype
    ) if use_amp else nullcontext():


        pred = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )


    pred = (
        pred
        .float()
        .cpu()
        .numpy()[0]
        *
        100
    )


    pred = np.clip(
        pred,
        0,
        100
    )


    return {
        "VQ": float(pred[0]),
        "IF": float(pred[1]),
        "AP": float(pred[2])
    }

# =========================
# MAIN
# =========================
# =========================
# MAIN
# =========================
@torch.no_grad()
def main():
    cfg = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor, model = load_model(cfg, device)

    if cfg.mode == "single":
        score = inference_single(
            model,
            processor,
            cfg.edited_image,
            cfg.source_images,
            cfg.instruction,
            cfg,
            device
        )

        print(
            f"VQ: {score['VQ']:.2f}"
        )

        print(
            f"IF: {score['IF']:.2f}"
        )

        print(
            f"AP: {score['AP']:.2f}"
        )
    else:
        # =========================
        # READ CSV
        # only:
        # edited_path, source_path, instruction
        # =========================
        df = pd.read_csv(cfg.test_csv)

        assert len(df.columns) >= 3, \
            "CSV should contain at least 3 columns: edited, source, instruction"

        dataset = MultiSourceInferDataset(
            df,
            cfg.test_img_root,
            processor,
            cfg
        )

        loader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=collate_fn(processor.tokenizer.pad_token_id),
            num_workers=cfg.num_workers,
        )

        use_amp = cfg.precision in ["fp16", "bf16"]
        amp_dtype = (
            torch.float16
            if cfg.precision == "fp16"
            else torch.bfloat16
        )


        # =========================
        # CREATE CSV HEADER
        # =========================
        import csv

        with open(cfg.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            writer.writerow([
                df.columns[0],
                df.columns[1],
                df.columns[2],
                "VQ",
                "IF",
                "AP"
            ])


        # =========================
        # INFERENCE + SAVE ONLINE
        # =========================
        sample_idx = 0

        with open(
            cfg.output_csv,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.writer(f)

            for batch in tqdm(loader):

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                pixel_values = batch["pixel_values"]
                image_grid_thw = batch["image_grid_thw"]

                if pixel_values is not None:
                    pixel_values = pixel_values.to(device)

                if image_grid_thw is not None:
                    image_grid_thw = image_grid_thw.to(device)


                with torch.autocast(
                    device_type="cuda",
                    dtype=amp_dtype
                ) if use_amp else nullcontext():

                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                    )


                # [B,3]
                out = (
                    out
                    .float()
                    .cpu()
                    .numpy()
                    * 100.0
                )

                out = np.clip(out, 0, 100)


                # =====================
                # WRITE EACH SAMPLE
                # =====================
                for j in range(len(out)):

                    row = df.iloc[sample_idx]

                    writer.writerow([
                        row.iloc[0],
                        row.iloc[1],
                        row.iloc[2],

                        float(out[j,0]),
                        float(out[j,1]),
                        float(out[j,2]),
                    ])

                    sample_idx += 1

                # flush，防止中断丢失
                f.flush()


        print(f"\nPrediction finished.")
        print(f"Saved -> {cfg.output_csv}")

if __name__ == "__main__":
    main()
