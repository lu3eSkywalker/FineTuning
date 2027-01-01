# FineTuning

Fine-tuning small language models on security tasks using **Unsloth + LoRA**.

This repo contains three hands-on notebooks that take `SmolLM-135M` from a base autocomplete model to a cybersecurity Q&A assistant, step by step:

1. **CPT** — Continued Pre-Training with a security knowledge graph (teaches domain knowledge)
2. **SFT** — Supervised Fine-Tuning on instruction–response pairs (teaches behavior)
3. **RLHF & DPO** — Preference alignment with chosen/rejected pairs (teaches what "good" looks like)

## What's inside

| Notebook | Goal | Technique |
|----------|------|-----------|
| `CPT_with_Unsloth_+_LoRA.ipynb` | Teach SmolLM-135M security knowledge from raw text | CPT + LoRA |
| `SFT.ipynb` | Turn it into a cybersecurity Q&A assistant | SFT + LoRA |
| `RLHF_DPO.ipynb` | Align responses using preference data | DPO + TRL + LoRA |

All three use **Unsloth** for fast, memory-efficient training and **LoRA** adapters so you can fine-tune on modest hardware (including free Colab T4 GPUs).

## Quick start

Each notebook is self-contained and runs top-to-bottom:

```bash
# 1. Open the notebook you want (e.g. in Colab or Jupyter)
jupyter notebook SFT.ipynb

# 2. Install dependencies (handled inside each notebook)
!pip install -q unsloth datasets
!pip install -q trl peft accelerate bitsandbytes   # RLHF/DPO only

# 3. Run all cells — models are loaded from Hugging Face automatically
```

No pre-downloaded weights or datasets are required; everything is fetched at runtime.

## Key ideas covered

- **CPT vs SFT**: CPT trains on raw text (all tokens); SFT trains on instruction–response pairs (response tokens only).
- **DPO data**: `(prompt, chosen, rejected)` triples — the loss pushes the chosen response up and the rejected one down.
- **LoRA adapters**: train only a small subset of parameters, then merge the adapter for deployment.
- **Pitfalls**: catastrophic forgetting (data mixing), reward hacking, and over-optimization.

## Requirements

- Python 3.10+
- PyTorch with CUDA (recommended) or CPU
- `unsloth`, `datasets`, `transformers`, `trl`, `peft`, `accelerate`, `bitsandbytes`

Install everything at once:

```bash
pip install unsloth datasets transformers trl peft accelerate bitsandbytes
```

## License

MIT
