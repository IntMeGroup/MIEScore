# MIEScore: A Human-Aligned Benchmark for Multi-Source Image Editing

## Dataset
You can download the MIEBench from the following link:
[MIEBench](https://huggingface.co/datasets/TmpAccount/MIEBench/tree/main)

## Model Weights
You can download the model weights from the following link:
[MIEScore](https://huggingface.co/TmpAccount/MIEScore/tree/main)

## Install

```bash
pip install -r requirements.txt
```

## Inference

```bash
python inference.py \
--mode single \
--model_dir ./checkpoint \
--base_model_dir Qwen/Qwen3-VL-8B-Instruct \
--edited_image ./edited.png \
--source_images ./source1.png ./source2.png \
--instruction "Transfer the style of source image to the edited object"
```
