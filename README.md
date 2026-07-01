# Edge-Optimised Object Detector with Model Compression — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Computer Vision Advanced · Project 4.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) and is the **same standardized dataset every learner uses** — so results are comparable. It is 100% synthetic and Square 1-owned (no third-party or personal data). You can also download it as a single file from the project page on Square 1.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Edge-Optimised Object Detector with Model Compression

Compress an object-detection model to run at 30 fps on an edge GPU using knowledge distillation, ONNX export, and post-training quantisation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Project structure

```
compress/
  teacher.py      # Teacher model definition
  distill.py      # Knowledge distillation training
  export.py       # ONNX export & INT8 quantisation
  benchmark.py    # Latency profiling
train.py          # End-to-end entry point
tests/            # Unit tests
dataset/          # Provided images + annotations
```

## Running

```bash
python train.py
```

## Tests

```bash
pytest tests/ -v
```
