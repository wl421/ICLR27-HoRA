# HoRA

### HoRA: Rethinking Multimodal Low-Rank Adaptation as Implicit Parameterization

<table align="center">
  <tr>
    <td align="center"><img src="assets/hora_V2.png" alt="HoRA Architecture" height="260"></td>
    <td align="center"><img src="assets/constrast.png" alt="HoRA Performance Comparison" height="260"></td>
  </tr>
</table>



## 🚀 Quick Start

### 1. Prepare Weights

#### Multi-modal Encoder Weights

- Video encoder: [clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14)
- Audio encoder: [Fine-tuned BEATs_iter3+ (AS2M) (cpt2)](https://github.com/microsoft/unilm/blob/master/beats/README.md)
- Projector (Q-Former) initialization: [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)

#### LLM Weights

- [LLaMA-2-7B-Chat-HF](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf)
- [Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct)

#### Pre-trained Projectors(LLaMA-2-7B)

- **VisualText:** [visual_pretrain.bin](https://huggingface.co/ahsgdxhs/Crab/blob/main/visual_pretrain.bin)
- **Audio-Visual-Text:** [visual_pretrain.bin](https://huggingface.co/ahsgdxhs/Crab/blob/main/visual_pretrain.bin) and [audio_pretrain.bin](https://huggingface.co/ahsgdxhs/Crab/blob/main/audio_pretrain.bin)

### 2. Prepare Datasets

This repository provides examples for both **audio-visual-text** and **visual-text** settings.

#### Pre-training Datasets

- Image and video pre-training data: [Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA/blob/main/TRAIN_AND_VALIDATE.md)
- Audio pre-training data: [AudioCaps](https://github.com/cdjkim/audiocaps)

#### Fine-tuning Datasets

##### Audio-Visual-Text

- AVE annotation & JSON: [AVE_data](https://huggingface.co/yake0409/MokA_AudioVisualText/tree/main/AVE_data)
- AVE raw audio/video: [AVE](https://github.com/YapengTian/AVE-ECCV18)
- MUSIC-AVQA annotation & JSON: [MUSIC_AVQA_data](https://huggingface.co/yake0409/MokA_AudioVisualText/tree/main/MUSIC_AVQA_data)
- MUSIC-AVQA raw audio/video: [MUSIC-AVQA](https://github.com/GeWu-Lab/MUSIC-AVQA)

##### Visual-Text

- LLaVA-Instruct-150K + AOK-VQA-12K annotation & JSON: [LLAVA_INSTRUCT_150K_AOKVQA12K](https://drive.google.com/file/d/1EEM3AsO6da_Hbb9I4YnhTN2V29mzS-rp/view)
- LLaVA-Instruct-150K + AOK-VQA-12K raw images: [COCO train2017](http://images.cocodataset.org/zips/train2017.zip)
- MME: [MME_Benchmark_release_version.zip](https://huggingface.co/datasets/darkyarding/MME/blob/main/MME_Benchmark_release_version.zip)
- MMBench: [MMBench_DEV_EN_legacy](https://github.com/open-compass/MMBench)
- POPE: [POPE](https://huggingface.co/datasets/lmms-lab/POPE)
- SEED-Bench: [SEED-Bench](https://huggingface.co/datasets/AILab-CVC/SEED-Bench)

## 🔑 Training

### Stage 1: Pre-training

Before pre-training, set the dataset paths in `AudioVisualText/dataset/pretrain_dataset.py` at lines 35, 36, 37, and 42.

Run visual and audio projector pre-training:

```bash
cd AudioVisualText
bash scripts/pretrain/pretrain_visual.sh
bash scripts/pretrain/pretrain_audio.sh
```

### Stage 2: Fine-tuning

#### Audio-Visual-Text Case

Read [AudioVisualText/README_AVT.md](AudioVisualText/README_AVT.md) for detailed information about path configuration, fine-tuning, inference, and evaluation.

#### Visual-Text Case

Read [VisualText/README_VT.md](VisualText/README_VT.md) for detailed information about path configuration, fine-tuning, inference, and evaluation.

## 📃 BibTeX

```bibtex
@article{hora2027,
  title={HoRA: Rethinking Multimodal Low-Rank Adaptation as Implicit Parameterization},
  author={},
  journal={},
  year={2027}
}
```

