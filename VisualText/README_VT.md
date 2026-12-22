# 🖼️📝 HoRA · Visual-Text Training & Inference Guide

❗️❗️❗️ The **root path** of every command below is `VisualText/`.

```bash
cd VisualText
```

Supported visual-text benchmarks: **MMBench · POPE · SEED-Bench · MME**.

---

## 🛠️ Basic Dependencies

```text
Python       == 3.10
PyTorch      == 2.5.1
transformers == 4.53.2
deepspeed    == 0.18.4
```

Install the remaining packages, such as `peft`, `pillow`, `opencv-python`, `pycocotools`, `jsonlines`, `datasets`, and `wandb`, according to your local environment.

---

## 📁 Path Configuration

Before running fine-tuning or inference, update the dataset and weight paths in the following files.

### 1. training data paths
Edit `train/train.py` (around lines 63 and 68);
Edit `eval_benchmarks/mmbench/mmbench.py` (around lines 110);
Edit `eval_benchmarks/mme/mme.py` (around lines 96);
Edit `eval_benchmarks/pope/pope.py` (around lines 86);
Edit `eval_benchmarks/seed/seed.py` (around lines 102-103 230);

Expected layout:

```text
dataset/VisualText/
├── llava_instruct_150k_aokvqa12k.json
├── train2017/                         # COCO train2017 images
├── MMBench/
│   └── MMBench_DEV_EN_legacy.tsv
├── MME_Benchmark_release_version/
├── POPE/
└── SEED-Bench/
    └── SEED-Bench-image/
```


### 2. weight paths
Edit `train/train.py` (around lines 441–450 and 494);
Edit `eval_benchmarks/mmbench/mmbench.py` (around lines 477-484 531);
Edit `eval_benchmarks/mme/mme.py` (around lines 494-501 548);
Edit `eval_benchmarks/pope/pope.py` (around lines 451-458 505);
Edit `eval_benchmarks/seed/seed.py` (around lines 521-528 575);

### 3. Fine-Tuning Script

Edit `shell/train.sh`:

- `LLM_NAME`: set to `llama` or `qwen`
- `OUTPUT_DIR`: output directory for trained checkpoints
- `--deepspeed`: DeepSpeed config path
- `--report_to`: set to `none` for local runs if you do not use Weights & Biases

### 4. Inference Scripts

Edit each benchmark script under `eval_benchmarks/<bench>/`:

- `<bench>.sh`: set `--model_path` to the trained HoRA checkpoint folder
- `<bench>.py`: set dataset paths and pretrained weight paths

The dataset paths used by the current scripts are:

```text
MMBench : dataset/VisualText/MMBench/MMBench_DEV_EN_legacy.tsv
MME     : dataset/VisualText/MME_Benchmark_release_version
POPE    : dataset/VisualText/POPE
SEED    : dataset/VisualText/SEED-Bench/SEED-Bench-image/
```

---

## 🏋️ Fine-Tuning

Make sure the paths in `train/train.py` and `shell/train.sh` are correct, then run:

```bash
bash shell/train.sh
```

The main HoRA hash parameters are configured in `shell/train.sh`:

```text
--hash_compression_image
--hash_seed_image
--hash_compression_text
--hash_seed_text
```

Keep these values unchanged between fine-tuning and inference.

Checkpoints are saved under `OUTPUT_DIR`, for example:

```text
checkpoints/<run_name>/
├── checkpoint-*/
└── ...
```

---

## 🤖 Inference

Each benchmark has its own shell and Python entrypoint:

```text
eval_benchmarks/
├── mmbench/        mmbench.py   mmbench.sh   eval_mmbench.py
├── mme/            mme.py       mme.sh       eval_mme.py   mme_score.py
├── pope/           pope.py      pope.sh      cal_pope.py
└── seed/           seed.py      seed.sh      eval_seed.py
```

Run inference:

```bash
# MMBench
cd eval_benchmarks/mmbench
bash mmbench.sh

# MME
cd eval_benchmarks/mme
bash mme.sh

# POPE
cd eval_benchmarks/pope
bash pope.sh

# SEED-Bench
cd eval_benchmarks/seed
bash seed.sh
```

Raw predictions are written to:

```text
eval_benchmarks/results/<BENCH>/<name_tag>/result_rank*.jsonl
```

Since inference uses distributed sampling, each GPU may produce its own shard. The evaluation scripts can either merge shards automatically or evaluate a single merged JSONL file.

---

## 🧪 Evaluation

All four evaluators support a directory of result shards or a single JSONL file:

```bash
# Option 1: evaluate a directory and merge shards automatically
python eval_benchmarks/<bench>/eval_<bench>.py --results_dir <path/to/shards>

# Option 2: evaluate a single JSONL file
python eval_benchmarks/<bench>/eval_<bench>.py --result_file <path/to/merged_or_custom.jsonl>
```

Examples:

```bash
# MMBench
python eval_benchmarks/mmbench/eval_mmbench.py --results_dir eval_benchmarks/results/MMBench/final_test

# MME
python eval_benchmarks/mme/eval_mme.py --result_file eval_benchmarks/results/MME/final_test

# POPE
python eval_benchmarks/pope/cal_pope.py --result_file eval_benchmarks/results/POPE/final_test

# SEED-Bench
python eval_benchmarks/seed/eval_seed.py --results_dir eval_benchmarks/results/SEED/final_test
```

---

## 📊 Our Results

| Backbone | MMBench Acc. | POPE Acc. | SEED-Bench Acc. | MME Score |
|---|---:|---:|---:|---:|
| LLaMA-2-7B-Chat | 61.42 | 80.08 | 45.64 | 1087.70 |
| Qwen2-7B-Instruct | 76.36 | 81.98 | 58.43 | 1236.58 |

---

## 🍃 Our Checkpoints

> 🔗 *(Pretrained checkpoints will be released after the review period. The current code supports reproducing the experiments from publicly available base models.)*

- 📃 **VisualText (HoRA, LLaMA-2-7B-Chat)**
- 📃 **VisualText (HoRA, Qwen2-7B-Instruct)**

---
