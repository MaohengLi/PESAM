# PESAM: Peak-End Routing of Affective Memory for Contextual Multimodal Sentiment Analysis

Official PyTorch implementation of **PESAM** (*Peak-End Selective Affective Memory*), a framework for contextual multimodal sentiment analysis (MSA) that separates linguistic context retention from selective historical multimodal memory construction.

## Overview

In multi-turn monologues and dialogues, preceding transcripts often establish coreference and evaluation targets even when earlier acoustic or visual expressions convey attitudes that no longer apply. **PESAM** addresses both *when* to activate historical multimodal memory and *which* prior utterances should supply multimodal anchors while keeping all preceding transcripts accessible in the language model prompt:

1. **Inputs and History-Free Initialization (Phase I)**: Trains a single-utterance multimodal regressor (`Llama-3.1-8B-Instruct` with LoRA + shared cross-modal/modality-specific encoder) and freezes its text branch to extract 11-dimensional ordinal sentiment states $\mathbf{z}_j^{\mathrm{T}}$ without using test labels or nonverbal history.
2. **Target-Conditioned Peak-End Routing**: Within a causal history window ($M=4$), constructs a window-mean reference $\bar{\mathbf{z}}_{\mathrm{mean}}$ and a peak-end reference $\bar{\mathbf{z}}_{\mathrm{pe}} = \frac{1}{2}(\mathbf{z}_p^{\mathrm{T}} + \mathbf{z}_e^{\mathrm{T}})$ where $p = \arg\max_{j \in \mathcal{J}_t} \|\mathbf{z}_j^{\mathrm{T}}\|_2$ and $e = \max \mathcal{J}_t$. Memory activates ($m_t = 1$, branch `C2`) only when the peak-end reference is closer to the target state than the window mean by margin $\epsilon$; otherwise $m_t = 0$ (branch `C1`) bypasses historical multimodal fusion while preserving the full preceding transcript prompt.
3. **Affective States and Transitions**: Encodes all available modalities (`{T, A, V}`) at the selected peak-end anchors and models ordered affective states $\mathbf{s}_l$ with original temporal lags $t - j_l$ together with pairwise transitions $\mathbf{u}_l$ toward the target via target-guided attention.
4. **Transcript and Multimodal Evidence Integration**: Injects bounded continuous residuals ($\frac{1}{2}\|\mathbf{e}\|_2 \tanh(\cdot)$) into dedicated target and history evidence token positions inside the LoRA-adapted LLM for joint sentiment intensity prediction.

---

## Main Benchmark Results

Mean and standard deviation across four fixed random seeds (`{42, 43, 45, 46}`):

| Benchmark | MAE $\downarrow$ | Corr $\uparrow$ | Multi-class Acc (%) $\uparrow$ | Acc-2 (%) $\uparrow$ | F1 (%) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CMU-MOSI** | **0.524 $\pm$ 0.011** | **0.900 $\pm$ 0.001** | **53.06 $\pm$ 0.60** (Acc-7) | **86.63 $\pm$ 0.97 / 89.48 $\pm$ 0.65** | **86.43 $\pm$ 1.09 / 89.38 $\pm$ 0.72** |
| **CMU-MOSEI** | **0.470 $\pm$ 0.003** | **0.834 $\pm$ 0.002** | **57.37 $\pm$ 0.82** (Acc-7) | **84.85 $\pm$ 0.55 / 89.48 $\pm$ 0.14** | **85.22 $\pm$ 0.47 / 89.44 $\pm$ 0.14** |
| **CH-SIMS** | **0.313 $\pm$ 0.009** | **0.784 $\pm$ 0.008** | **73.41 $\pm$ 1.21** (Acc-3) | **78.23 $\pm$ 0.88** | **77.60 $\pm$ 1.25** |

*Note*: On `CMU-MOSI` and `CMU-MOSEI`, `Acc-2` and `F1` are reported as `has-0 / non-0` (`negative / non-negative` vs. `negative / positive`). Each dataset is trained and evaluated on its own official `train / valid / test` split.

---

## Repository Structure

```text
PESAM/
├── configs/
│   ├── phase1/                 # Phase-I history-free single-utterance configs
│   │   ├── cmu_mosi.yaml
│   │   ├── cmu_mosei.yaml
│   │   └── ch_sims.yaml
│   └── pesam/                  # Phase-II contextual PESAM configs
│       ├── cmu_mosi.yaml
│       ├── cmu_mosei.yaml
│       └── ch_sims.yaml
├── scripts/
│   ├── train_pesam.py          # Unified Phase-I / Phase-II / ablation training CLI
│   ├── extract_routing_states.py # Offline frozen Phase-I ordinal text-state extractor
│   └── evaluate_predictions.py # Single-seed and multi-seed metric evaluation
├── src/affect_trajectory/      # Core PESAM encoders, peak-end router, memory, and LLM fusion
├── tests/                      # Unit tests for routing, ablations, masking, and metrics
├── pyproject.toml
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/MaohengLi/PESAM.git
cd PESAM
pip install -e ".[dev]"

# Verify installation with unit tests (CPU-friendly, no external downloads needed)
pytest -q
```

---

## Data & Pretrained Backbone Preparation

1. **LLM Backbone**: Place `meta-llama/Llama-3.1-8B-Instruct` under `models/Llama-3.1-8B-Instruct` (or update `qwen_model` / `routing_qwen_model` in the YAML config).
2. **Dataset Feature Caches**: Organize each benchmark cache under `data/{cmu_mosi,cmu_mosei,ch_sims}/` with three files:
   - `manifest.jsonl`: One JSON record per utterance containing `sample_id`, `source_id`, `split` (`train`/`valid`/`test`), `text`, `label` (normalized to `[-1, 1]`), `label_native` (`[-3, 3]` on MOSI/MOSEI; `[-1, 1]` on CH-SIMS), and chronological ordering metadata.
   - `metadata.json`: Feature dimensions (`dims`: `[768, 768, 768]` for `CMU-MOSI`; `[768, 842, 768]` with `audio_legacy_dim: 74` for `CMU-MOSEI`; `[768, 801, 768]` with `audio_legacy_dim: 33` for `CH-SIMS`).
   - `features.npz`: Utterance-level `features` (`float32`, shape `[N, D_T + D_A + D_V]`) from frozen `BERT`, `Wav2Vec2`, and `CLIP-ViT-L/14` extractors, plus modality availability `masks` (`bool`, shape `[N, 3]`).

---

## Training & Evaluation Pipeline

Below is the complete three-stage workflow on `CMU-MOSI` (replace `cmu_mosi` with `cmu_mosei` or `ch_sims` for the other benchmarks).

### 1. Phase-I History-Free Initialization

```bash
python scripts/train_pesam.py --config configs/phase1/cmu_mosi.yaml --seed 42
```

### 2. Offline Ordinal Text-State Extraction

Extract 11-bin ordinal sentiment states $\mathbf{z}_j^{\mathrm{T}}$ from the frozen Phase-I text branch:

```bash
python scripts/extract_routing_states.py --config configs/pesam/cmu_mosi.yaml
```

### 3. Phase-II Contextual PESAM Training

Train full contextual PESAM across the four benchmark seeds (`42, 43, 45, 46`):

```bash
for SEED in 42 43 45 46; do
  python scripts/train_pesam.py --config configs/pesam/cmu_mosi.yaml --seed ${SEED}
done
```

### 4. Component, Routing, and Modality Ablations

Run any audited single-factor ablation directly via `--ablation`:

```bash
# Five subsection-aligned module ablations (Sec. III-A to III-E)
for ABL in wo_hfi wo_tcpr wo_ast wo_tmei wo_aux_losses; do
  python scripts/train_pesam.py --config configs/pesam/cmu_mosi.yaml --seed 45 --ablation ${ABL}
done

# Routing policy comparisons (When & Which)
for ABL in always_on recent2 no_memory; do
  python scripts/train_pesam.py --config configs/pesam/cmu_mosi.yaml --seed 42 --ablation ${ABL}
done

# Modality subset ablations ({T}, {A}, {V}, {T,A}, {T,V}, {A,V})
for ABL in modality_t_only modality_a_only modality_v_only modality_ta modality_tv modality_av; do
  python scripts/train_pesam.py --config configs/pesam/cmu_mosi.yaml --seed 42 --ablation ${ABL}
done
```

### 5. Evaluation

Evaluate a single run or aggregate multi-seed (`mean ± std`) results:

```bash
# Single run
python scripts/evaluate_predictions.py \
  --manifest data/cmu_mosi/manifest.jsonl \
  --predictions outputs/cmu_mosi/pesam_seed42 \
  --scale 3.0

# Four-seed summary (use --scale 1.0 for CH-SIMS)
python scripts/evaluate_predictions.py \
  --manifest data/cmu_mosi/manifest.jsonl \
  --predictions \
    outputs/cmu_mosi/pesam_seed42 \
    outputs/cmu_mosi/pesam_seed42_seed43 \
    outputs/cmu_mosi/pesam_seed42_seed45 \
    outputs/cmu_mosi/pesam_seed42_seed46 \
  --scale 3.0
```

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{li2026pesam,
  author  = {Li, Maoheng and Zhou, Ling and Zhong, Xian and Li, Tao and Huang, Xiaohua and Huang, Rubing},
  title   = {{PESAM}: Peak-End Routing of Affective Memory for Contextual Multimodal Sentiment Analysis},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
