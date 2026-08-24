# GPT-SoVITS Voice Clone — V2

An end-to-end, low-VRAM pipeline for building a clean speech dataset and fine-tuning a
[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) **V2** text-to-speech voice model
from a single narrator. It covers dataset preparation, zero-shot cloning,
fine-tuning, objective evaluation, and a local inference web UI.

The whole workflow is tuned to run on a **4 GB VRAM laptop GPU** (validated on an
ASUS TUF with an NVIDIA GeForce RTX 3050 Laptop GPU).

> **Responsible use.** This project clones a real person's voice for research and
> personal experimentation. Do not use the trained model to impersonate, deceive, or
> generate content attributed to the source speaker without clear disclosure and consent.
> You are responsible for how you use these weights.

---

## What's included

| Path | Description |
| --- | --- |
| `build_dataset.py` | Parses the SRT + audio, isolates vocals, and emits a GPT-SoVITS V2 dataset (32 kHz mono) plus reference/held-out clips. |
| `verify_separation.py` | Quantifies background-music removal (speech vs. non-speech RMS). |
| `gpt_sovits_pipeline.py` | Resumable runner: zero-shot → feature extraction → SoVITS train → GPT train → fine-tuned synthesis → verify → serve. |
| `verify_gpt_sovits_outputs.py` | Objective comparison: audio integrity, ASR word-error-rate, and speaker-embedding cosine similarity. |
| `run_gpt_sovits.bat` | Windows launcher that uses the pinned Conda environment. |
| `models/` | Final trained weights (tracked with Git LFS). |
| `samples/` | Original vs. zero-shot vs. fine-tuned outputs and the evaluation report. |

The upstream `GPT-SoVITS/` checkout is **not** committed — clone it separately (see below).

---

## Trained models (`models/`)

| File | Stage | Size |
| --- | --- | --- |
| `my_voice-e10.ckpt` | GPT (semantic / prosody), epoch 10 | ~148 MB |
| `my_voice_e8_s1888.pth` | SoVITS (vocoder / timbre), epoch 8 | ~81 MB |

Both weights are used **together** at inference time. They are stored via
[Git LFS](https://git-lfs.com); make sure LFS is installed before cloning:

```powershell
git lfs install
git clone https://github.com/utsabfdahal/gpt-sovits-voice-clone.git
```

---

## Results

Evaluated on a **held-out** sentence that was excluded from training
(`samples/original.wav` is the real reference; full numbers in `samples/report.json`):

| Output | Speaker similarity vs. original | Word error rate |
| --- | --- | --- |
| Zero-shot (base V2) | 0.6273 | 0.0 |
| **Fine-tuned** | **0.8812** | 0.0 |

Fine-tuning improved speaker similarity by **+0.2539** with no loss of intelligibility
and no clipping.

Listen to `samples/original.wav`, `samples/zero_shot.wav`, and `samples/fine_tuned.wav`
to compare.

---

## Setup

1. **Create the environment** (Python 3.10, Conda / Miniforge recommended):

   ```powershell
   conda create -n GPTSoVits python=3.10 -y
   conda activate GPTSoVits
   ```

2. **Clone the upstream engine** into `GPT-SoVITS/` and install its requirements:

   ```powershell
   git clone https://github.com/RVC-Boss/GPT-SoVITS.git
   pip install -r GPT-SoVITS/requirements.txt
   ```

   Install a CUDA build of PyTorch that matches your GPU (this project was validated
   on `torch==2.6.0+cu124` / `torchaudio==2.6.0+cu124`).

3. **Download the GPT-SoVITS V2 pretrained models** into
   `GPT-SoVITS/GPT_SoVITS/pretrained_models/` as documented upstream.

---

## Usage

Build a dataset from your own source audio + subtitles:

```powershell
python build_dataset.py
```

Run the full pipeline (each stage is resumable):

```powershell
python gpt_sovits_pipeline.py --stage all
```

Or run individual stages:

```powershell
python gpt_sovits_pipeline.py --stage zero-shot     # base-model clone
python gpt_sovits_pipeline.py --stage prepare       # feature extraction
python gpt_sovits_pipeline.py --stage train         # SoVITS + GPT fine-tuning
python gpt_sovits_pipeline.py --stage fine-tuned    # synthesize with trained weights
python gpt_sovits_pipeline.py --stage verify        # objective comparison report
python gpt_sovits_pipeline.py --stage serve         # local web UI on http://127.0.0.1:9872
```

### Training configuration (4 GB VRAM)

- GPT-SoVITS **V2** (materially lighter than V3/V4)
- FP16, batch size 1, single GPU, sequential SoVITS → GPT training
- SoVITS: 8 epochs · GPT: 10 epochs · no DPO
- Clips capped at ~9.9 s, 2 dataloader workers

---

## License

Code in this repository is released under the MIT License. The GPT-SoVITS engine and its
pretrained models are governed by their own upstream licenses.
