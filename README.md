<h1 align="center">REAL</h1>
<h3 align="center">Reward Modeling through Evidence-Linked Analysis of Lifelikeness in Generated Speech</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2611.12406"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="arXiv Paper"></a>
  <a href="https://huggingface.co/XingChen-AGI/Xing-Audio-RealJudge"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Model-goldenrod" alt="Hugging Face"></a>
  <a href="https://modelscope.cn/models/XingChen-AGI/Xing-Audio-RealJudge"><img src="https://img.shields.io/badge/ModelScope-Model-624AFF" alt="ModelScope"></a>
  <a href="https://huggingface.co/datasets/XingChen-AGI/Xing-Audio-RealEval"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset-goldenrod" alt="Hugging Face Dataset"></a>
  <a href="https://modelscope.cn/datasets/XingChen-AGI/Xing-Audio-RealEval"><img src="https://img.shields.io/badge/ModelScope-Dataset-624AFF" alt="ModelScope Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-007EC6.svg" alt="Apache License 2.0"></a>
</p>

---

## 📖 Introduction

As text-to-speech (TTS) systems become increasingly intelligible and natural, evaluating generated speech requires sensitivity to subtle differences in human delivery. An overall quality score or pairwise preference offers limited insight into where an utterance sounds unnatural and which acoustic observations support the decision.

**REAL** introduces **R**eward modeling through **E**vidence-linked **A**nalysis of **L**ifelikeness in generated speech. Given a shared reference text and two candidate utterances, REAL produces a structured comparison that links local audio spans → perceptual phenomena → affected dimensions → overall preference.

Limitations: This work represents our initial exploration of reward modeling for generated speech, with a current focus on Chinese speech. There remains room to improve REAL-Judge's generalization, the comprehensiveness of its perceptual analyses, and the reliability of fine-grained evaluation of high-quality speech.

## 🏗 Architecture Overview

### REAL-Jury: Evidence Construction

A coordinator collects independent observations from speech-understanding models and uses character-level timestamp alignment to establish shared temporal coordinates. It identifies agreements, omissions, and conflicts, then requests targeted re-examination of disputed characters or audio spans. The consolidated report connects each relevant observation to the perceptual dimension and final preference it supports. Reports are retained when their independently predicted preferences agree with human annotations. 

<div align="center">
  <img src="assets/REAL-Jury.jpg" width="100%" alt="REAL-Jury">
  <p><em>Figure 1: Overview of REAL-Jury. Independent analyses and timestamp alignment are iteratively reconciled into structured reports, which are filtered by human preferences to construct evidence-linked training data for REAL-Judge.</em></p>
</div>

### REAL-Judge: Evidence-Linked Reward Modeling

REAL-Judge receives an evaluation instruction, a reference text, and two candidate utterances. Explicit time markers are interleaved with audio representations at a default interval of 2 seconds, providing temporal coordinates for localized comparisons. Low-rank adaptation (LoRA) trains the model to generate REAL-Jury's structured reports while keeping the backbone frozen.

At inference time, the model directly generates the comparison report from the text and paired audio; REAL-Jury and human annotations are required only during supervision construction.

<div align="center">
  <img src="assets/REAL-Judge.jpg" width="85%" alt="REAL-Judge">
  <p><em>Figure 2: REAL-Judge learns dimension-wise analysis and overall preference from evidence-linked reports.</em></p>
</div>

### REAL-Eval: Two-tier Preference Evaluation

| Tier | Pairs | Focus |
| --- | ---: | --- |
| REAL-Eval-Standard | 400 | Chinese pairs from the regular and expressive subsets of SpeechJudge-Eval, covering salient quality and human-likeness differences under monolingual and cross-lingual reference conditions. |
| REAL-Eval-Fine | 207 | Subtle delivery differences across six application domains, using speech from OmniVoice, Qwen3-TTS-1.7B-Base, VoxCPM2, and CosyVoice3. |

## 📥 Model Download

REAL-Judge inference loads three components: the MiMo-Audio tokenizer, the MiMo-Audio-7B-Instruct backbone, and the REAL-Judge LoRA adapter.

| Component | 🤗 Hugging Face | ModelScope | Local directory |
| :--- | :--- | :--- | :--- |
| MiMo-Audio-Tokenizer | [MiMo-Audio-Tokenizer](https://huggingface.co/XiaomiMiMo/MiMo-Audio-Tokenizer) | [MiMo-Audio-Tokenizer](https://modelscope.cn/models/XiaomiMiMo/MiMo-Audio-Tokenizer) | `pretrained_model/MiMo-Audio-Tokenizer` |
| MiMo-Audio-7B-Instruct | [MiMo-Audio-7B-Instruct](https://huggingface.co/XiaomiMiMo/MiMo-Audio-7B-Instruct) | [MiMo-Audio-7B-Instruct](https://modelscope.cn/models/XiaomiMiMo/MiMo-Audio-7B-Instruct) | `pretrained_model/MiMo-Audio-7B-Instruct` |
| REAL-Judge (LoRA) | [REAL-Judge](https://huggingface.co/XingChen-AGI/Xing-Audio-RealJudge) | [REAL-Judge](https://modelscope.cn/models/XingChen-AGI/Xing-Audio-RealJudge) | `pretrained_model/REAL-Judge` |

After activating your Python environment, download the models from the repository root:

```bash
pip install -U huggingface_hub, modelscope

hf download XiaomiMiMo/MiMo-Audio-Tokenizer \
  --local-dir ./pretrained_model/MiMo-Audio-Tokenizer
hf download XiaomiMiMo/MiMo-Audio-7B-Instruct \
  --local-dir ./pretrained_model/MiMo-Audio-7B-Instruct
hf download XingChen-AGI/Xing-Audio-RealJudge REAL-Judge/ \
  --local-dir ./pretrained_model/REAL-Judge

# Or from ModelScope
modelscope download --model XiaomiMiMo/MiMo-Audio-Tokenizer \
  --local_dir ./pretrained_model/MiMo-Audio-Tokenizer
modelscope download --model XiaomiMiMo/MiMo-Audio-7B-Instruct \
  --local_dir ./pretrained_model/MiMo-Audio-7B-Instruct
modelscope download --model XingChen-AGI/Xing-Audio-RealJudge REAL-Judge/ \
  --local_dir ./pretrained_model/REAL-Judge

# After downloading, the `pretrained_model/` directory should be organized as follows:
# pretrained_model/
# ├── MiMo-Audio-Tokenizer/
# ├── MiMo-Audio-7B-Instruct/
# └── REAL-Judge/
```



## 🚀 Quickstart

### Prerequisites (Linux)

- Python 3.10.
- An NVIDIA GPU with CUDA 12.x and bfloat16 support.
- A CUDA toolkit and build tools compatible with PyTorch and FlashAttention.

### 1. Installation

Clone or download this repository, then create an environment from its root:

```bash
git clone https://github.com/XingChen-AGI/Xing-Audio-RealJudge.git
cd Xing-Audio-RealJudge

python3 -m venv /path/realjudge
source /path/realjudge/bin/activate

pip install --upgrade pip setuptools wheel
pip install torch==2.6.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install transformers==4.49.0 peft==0.18.1 soundfile tqdm numpy
pip install packaging ninja
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

The PyTorch, TorchAudio, and Transformers versions above follow the [MiMo-Audio dependency configuration](https://github.com/XiaomiMiMo/MiMo-Audio/blob/main/requirements.txt). The additional packages cover imports used by this repository's inference code and LoRA loader. The PyTorch command selects CUDA 12.4 wheels; choose compatible wheels for your environment when using a different CUDA setup.


### 2. Prepare Model Paths

Download the three components listed above. [`generate.py`](generate.py) uses these backbone and tokenizer paths:

```python
model_path = "pretrained_model/MiMo-Audio-7B-Instruct"
mimo_audio_tokenizer_path = "pretrained_model/MiMo-Audio-Tokenizer"
```

Update these two variables if you store the models elsewhere. Supply the REAL-Judge adapter directory with `--lora_path`.

### 3. Prepare Paired Audio Inputs

Create a JSON Lines file, with one independent JSON object per line. Each item contains a reference text and two audio paths. For example, save the following as `test.jsonl`:

```json
{"target_text":"今天天气很好，我们一起去公园散步吧。","audioA":{"wav":"/path/to/audio_a.wav"},"audioB":{"wav":"/path/to/audio_b.wav"}}
```

The script also accepts this alternative schema:

```json
{"target_text":"今天天气很好，我们一起去公园散步吧。","audioA_path":"/path/to/audio_a.wav","audioB_path":"/path/to/audio_b.wav"}
```

Replace the example paths with actual audio files. Both utterances should correspond to the same reference text. Relative audio paths are resolved from the current working directory.

### 4. Run Inference

Run the following command from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --input_file ./test.jsonl \
  --output_dir ./result \
  --lora_path ./pretrained_model/REAL-Judge
```

The provided entry point loads the model on CUDA. [`generate.sh`](generate.sh) is an alternative launcher; customize its environment paths, input file, adapter path, and GPU selection before use.


## 📂 Core Structure

The current repository provides the REAL-Judge inference implementation and supporting model code.

```text
REAL/
├── assets/
├── pretrained_model/
│   ├── MiMo-Audio-Tokenizer/          # Downloaded audio tokenizer
│   ├── MiMo-Audio-7B-Instruct/        # Downloaded backbone
│   └── REAL-Judge/                   # Downloaded REAL-Judge
├── src/
│   ├── mimo_audio/
│   │   ├── mimo_audio.py             # Model loading, time markers, and inference
│   │   ├── modeling_mimo_audio.py    # MiMo-Audio model implementation
│   │   ├── process_speechdata.py     # Speech input processing
│   │   └── templates.py              # Evaluation prompt and report template
│   └── mimo_audio_tokenizer/         # Audio tokenizer implementation
├── generate.py                       # Paired-audio evaluation entry point
├── generate.sh                       # Configurable shell launcher
├── requirements.txt                  # Repository dependencies
└── LICENSE
```

## ✒️ Citation

If you use REAL in your research, please cite the manuscript:

<!-- Update the year and publication metadata when the paper is released. -->
```bibtex
@misc{song2026real,
  title={REAL: Reward Modeling through Evidence-Linked Analysis of Lifelikeness in Generated Speech},
  author={Song, Yaodong and Lian, Jie and Yang, Xusheng and Zhao, Genliang and Chen, Hongjie and Kang, Jian and Ling, Zhen-Hua and Li, Jie and Li, Yongxiang},
  year={2026},
  url={https://arxiv.org/abs/2611.12406}
}
```

## 🙏 Acknowledgements

<p align="center">
  <a href="https://github.com/XiaomiMiMo/MiMo-Audio"><img src="https://img.shields.io/badge/MiMo--Audio-2563EB?style=for-the-badge&logo=github&logoColor=white" alt="MiMo-Audio"></a>
  &nbsp;
  <a href="https://github.com/XiaomiMiMo/MiMo-Audio-Training"><img src="https://img.shields.io/badge/MiMo--Audio--Training-2563EB?style=for-the-badge&logo=github&logoColor=white" alt="MiMo-Audio-Training"></a>
  &nbsp;
  <a href="https://github.com/OpenMOSS/MOSS-Audio"><img src="https://img.shields.io/badge/MOSS--Audio-7C3AED?style=for-the-badge&logo=github&logoColor=white" alt="MOSS-Audio"></a>
    &nbsp;
  <a href="https://github.com/AmphionTeam/SpeechJudge"><img src="https://img.shields.io/badge/Speech--Judge-7C3AED?style=for-the-badge&logo=github&logoColor=white" alt="SpeechJudge"></a>
</p>

## ⚖️ License

The repository includes the [Apache License 2.0](LICENSE). Upstream copyright notices are retained in the source files. Refer to the corresponding model repositories for the licenses of downloaded weights.
