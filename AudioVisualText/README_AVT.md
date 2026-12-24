# 🎧📽️📝 HoRA · Audio-Visual-Text Training & Inference Guide

❗️❗️❗️ The **root path** of every command below is `AudioVisualText/`.

```bash
cd AudioVisualText
```

## 🛠️ Basic Dependencies

```text
Python       == 3.10
PyTorch      == 2.4.1
transformers == 4.37.2
deepspeed    == 0.18.3
```

---

## 📁 Path Configuration

Before running fine-tuning or inference, update the dataset and weight paths in the following files.

### 1. dataset paths
Edit `dataset/unified_dataset.py` (around lines 59, 94–95, 285, 317–318);

Expected layout:
```
├── AVE_data
│   ├── converted_label/
│   ├── audio_data/           # *.mp3
│   ├── AVE/                  # *.mp4
│   ├── train_samples_ave.json
│   ├── test_samples_ave.json
│   └── Annotations.txt
└── MUSIC_AVQA_data
    ├── train_samples_with_reasoning_avqa.json
    ├── test_samples_avqa.json
    ├── audio_data/           # *.mp3
    └── video_data/           # *.mp4
```

### 2. weight encoder
Edit `scripts/finetune/finetune_hash.py` (around lines 265–278);
Edit `models/multimodal_encoder.py` (around lines 34,87,173,208);

---

## 🏋️ Stage 1 · Fine-tuning with HoRA

### ▶️ Fine-tune on AVE

```bash
sh scripts/finetune/ft_ave_hora.sh
```


### ▶️ Fine-tune on MUSIC-AVQA

```bash
sh scripts/finetune/ft_musicavqa_hora.sh
```

---

## 🤖 Inference

### 🔧 Before running

1. Set `--ckpt_dir` in the inference script to **your trained checkpoint folder** (the one containing `adapter_model.bin`).
2. Set `--inference_output_dir` to the folder where JSONL predictions should be written.
3. Re-confirm `vit_ckpt_path` / `BEATs_ckpt_path` / `model_name_or_path` — they must match what you used during fine-tuning.
4. Keep the HoRA hash hyper-parameters (`--*_hash_seed`, `--*_hash_compression`, `--*_hash_use_xi`) **identical** to training.

### ▶️ Inference on AVE

```bash
sh scripts/finetune/infer_ave.sh
```

### ▶️ Inference on MUSIC-AVQA

```bash
sh scripts/finetune/infer_avqa.sh
```

The predictions are written to:

```
$inference_output_dir/inference_ave.jsonl      # AVE
$inference_output_dir/inference_avqa.jsonl     # MUSIC-AVQA
```

> 💡 Because inference uses `DistributedSampler`, each GPU produces its own shard (e.g. `result_rank0.jsonl`, `result_rank1.jsonl`, …). They are merged automatically by `inference_cut.py`, but you can also concat them manually if needed.

---

## 🧪 Evaluation

Open the evaluator and set your JSONL path + dataset annotation path:

```
scripts/evaluation/ave_eval.py
scripts/evaluation/avqa_eval.py
```

Then compute the accuracy:

```bash
# AVE
python scripts/evaluation/ave_eval.py

# MUSIC-AVQA
python scripts/evaluation/avqa_eval.py
```

---

## 📊 Our Results


| Backbone | AVE Acc. | MUSIC-AVQA Acc. |
|---|---:|---:|
| LLaMA-2-7B-Chat | 78.88 | 79.29 |
| Qwen2-7B-Instruct | 80.16 | 79.60 |

> **Note:** For LLaMA-2-7B-Chat, the AVE accuracy of 78.88% corresponds to the released checkpoint, while the paper reports an average of 78.39% over four runs.
---

## 🍃 Our Checkpoints

> 🔗 *(Fine-tuned checkpoints are available on Hugging Face.)*

- 📃 **AVE (HoRA, LLaMA-2-7B-Chat)**: [AVE](https://huggingface.co/wangli303/ICLR27_HoRA_checkpoint/tree/main/HoRA_AudioVisualText/HoRA_AVE_checkpoint)
- 📃 **MUSIC-AVQA (HoRA, LLaMA-2-7B-Chat)**: [MUSIC-AVQA](https://huggingface.co/wangli303/ICLR27_HoRA_checkpoint/tree/main/HoRA_AudioVisualText/HoRA_AVQA_checkpoint)

---
