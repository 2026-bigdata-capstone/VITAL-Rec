# VITAL-Rec

**VITAL-Rec** (**V**ision-**I**mage-**T**ext **A**ligned **L**atent **Rec**ommender) — a two-tower multimodal recommender that aligns review text and review/product images with collaborative ID embeddings to predict user ratings.

## Overview

This repository provides the implementation of **VITAL-Rec**, a multimodal review-based recommendation model that jointly leverages **textual semantics**, **visual cues**, and **collaborative signals** for fine-grained rating prediction.

Conventional review-based recommenders rely almost exclusively on text, which often fails to capture the visual context that drives consumer preferences in domains such as apparel, beauty, and lifestyle products. VITAL-Rec addresses this limitation by aligning **review-side** and **item-side** modalities within a unified two-tower architecture:

- **Text features** are extracted from review and item descriptions with a pre-trained **RoBERTa** encoder.
- **Image features** are extracted from review attachments and item photos with a pre-trained **Vision Transformer (ViT)**.
- **Collaborative features** come from learned **user / item ID embeddings**.

The two modalities are projected into a shared latent space and combined through a **gated modality fusion** module, allowing the model to adaptively weight text and image evidence per (user, item) pair. The user and item towers are then merged via element-wise interaction, absolute difference, ID dot product, and ID Hadamard product, producing a rich joint representation that is decoded into a rating score by a residual MLP.

## Requirements

- python >= 3.10
- tensorflow == 2.18.0
- torch == 2.6.0
- transformers == 4.51.0
- numpy == 1.26.4
- pandas == 2.2.3
- scikit-learn == 1.6.1
- pyarrow == 14.0.2
- Pillow == 11.1.0
- requests == 2.32.3
- PyYAML == 6.0.2
- tqdm == 4.67.1

> TensorFlow is used to define and train the recommender, while PyTorch + Hugging Face Transformers are used only for **feature extraction** (RoBERTa, ViT). The cached embeddings are then consumed by the TensorFlow model, so the two frameworks never run concurrently on the GPU.

## Repository Structure

```bash
├── data/                        # Dataset directory
│   ├── raw/                     # Original review & metadata files (.jsonl.gz)
│   ├── images/                  # Downloaded review / item images
│   └── preprocessed/            # Cached parquet with extracted embeddings
│
├── model/                       # Model definitions
│   └── vital_rec.py             # VITAL-Rec architecture (two-tower + gated fusion)
│
├── src/                         # Core source code
│   ├── config.yaml              # Data, model, training, and extractor settings
│   ├── path.py                  # Project path and directory management
│   ├── utils.py                 # Seed, device, YAML, parquet I/O, metrics
│   ├── data.py                  # DataProcessor: load, merge, extract, split
│   ├── image_download.py        # Parallel image downloader for item / review URLs
│   ├── roberta.py               # RoBERTa text feature extractor
│   └── vit.py                   # ViT image feature extractor
│
├── main.py                      # Entry point for training and evaluation
├── requirements.txt             # Python package dependencies
├── LICENSE                      # MIT License
├── README.md                    # Project documentation
└── .gitignore                   # Git ignore configuration
```

## Model Description

<p align="center">
  <img src="data/architecture.png" alt="VITAL-Rec model architecture" width="850">
</p>

VITAL-Rec is built around a **symmetric two-tower** design in which a *user (review-side) tower* and an *item (product-side) tower* consume the same modality types but from different perspectives.

Each tower receives three inputs:

| Tower | ID embedding | Text feature (RoBERTa) | Image feature (ViT) |
|-------|--------------|------------------------|----------------------|
| **User tower** | `user_id` | review text embedding | review image embedding |
| **Item tower** | `item_id` (`parent_asin`) | item description embedding | item image embedding |

### Modality projection

Each text / image embedding is normalized with **LayerNorm** and projected to a shared `projection_dim` latent space through a Dense + LayerNorm + activation + dropout block. This ensures that 768-d RoBERTa and 768-d ViT features live in a comparable subspace before fusion.

### Gated modality fusion

Inside each tower, the text and image projections are fused through a **per-dimension sigmoid gate**:

```
gate  = σ(W · [text_proj ; image_proj])
fused = gate ⊙ text_proj + (1 − gate) ⊙ image_proj
```

This lets the model decide, channel by channel, how much to trust text versus image for the current example.

### ID-conditioned tower

The user/item ID embedding is projected, layer-normalized, and combined with the fused multimodal vector through an element-wise product. The tower input is then `[id_proj ; multimodal ; id_proj ⊙ multimodal]`, which is passed through a stack of **residual MLP blocks** (Dense → LN → activation → Dense → LN → skip) to produce the final tower representation.

### Cross-tower interaction & rating head

The user and item towers are fused through multiple interaction signals:

- `user_tower ⊙ item_tower` (element-wise product)
- `|user_tower − item_tower|` (absolute difference)
- `user_id_proj ⊙ item_id_proj` (collaborative interaction)
- `user_id_proj · item_id_proj` (collaborative dot product)

These are concatenated and decoded by another stack of residual blocks ending in a single **linear regression head** that predicts the rating score.

## How to Run

### 1. Environment Setup

Create a virtual environment (Python ≥ 3.10 recommended) and install the dependencies.

#### Option A — `venv`

```bash
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

#### Option B — `conda`

```bash
conda create -n vital-rec python=3.10
conda activate vital-rec
pip install -r requirements.txt
```

### 2. Data Preparation

VITAL-Rec is designed for the [Amazon Reviews](https://amazon-reviews-2023.github.io/) format. Place the gzipped review and metadata files under `data/raw/`:

```
data/raw/
├── Subscription_Boxes.jsonl.gz          # user reviews
└── meta_Subscription_Boxes.jsonl.gz     # item metadata (incl. image URLs)
```

The filenames are configurable in `src/config.yaml` (`data.review_gz`, `data.meta_gz`).

On the first run, `DataProcessor`:

1. Loads and merges reviews with item metadata on `parent_asin`.
2. Downloads item and review images into `data/images/` (parallel, with retry).
3. Extracts **RoBERTa** embeddings for review text and item descriptions.
4. Extracts **ViT** embeddings for item and review images.
5. Caches the fully featurized table to `data/preprocessed/preprocessed_data.parquet`.

Subsequent runs reuse the cached parquet, so feature extraction only happens once.

### 3. Configuration

All hyperparameters, paths, and extractor settings live in `src/config.yaml`. Key knobs:

```yaml
model:
  embedding_dim : 64          # ID embedding size
  mlp_dims      : [128, 64]   # tower residual block widths
  fusion_dims   : [128, 64]   # cross-tower residual block widths
  dropout       : 0.15

training:
  learning_rate : 0.0005
  batch_size    : 32
  epochs        : 100

early_stopping:
  monitor   : val_loss
  patience  : 5
  min_delta : 0.001
```

You can also switch the underlying text / vision encoders by editing `roberta.model_ckpt` and `vit.model_ckpt` (any Hugging Face checkpoint with a compatible architecture).

### 4. Train and Evaluate

```bash
python main.py
```

The script will:

1. Set seeds and detect the best available device (CUDA → MPS → CPU).
2. Run the data preprocessing / feature extraction pipeline.
3. Build the VITAL-Rec model and print a Keras summary.
4. Train with early stopping on the validation set.
5. Report **RMSE**, **MAE**, **MSE**, and **MAPE** on the held-out test split.

## Citation

If you use this repository in your research, please cite it as:

```bibtex
@misc{vitalrec2026,
  title  = {VITAL-Rec: Vision-Image-Text Aligned Latent Recommender for Multimodal Review-based Recommendation},
  author = {SeonU},
  year   = {2026},
  note   = {GitHub repository}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Contact

For questions, issues, or research collaboration, please open an issue on GitHub or reach out directly.

**SeonU**
Author & Maintainer

_Last updated: May 2026_
