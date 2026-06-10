# Pre-Consensus Block Optimization for Blockchain Systems using AI/ML

Research prototype that simulates **Bitcoin-style block construction** from a live mempool. It compares classical miner heuristics against **gradient-boosted ML** (latency regression + learning-to-rank) and an **optimizer** that refines miner blocks using AI scores.

Built for mempool intelligence research at **KLE Technological University**.

**Team:** [Pavan Nagesh](https://github.com/PavanNagesh) · [Sanjana Shetti](https://github.com/sanjanashetti13)

---

## Highlights

- **Live mempool feed** from [mempool.space](https://mempool.space) REST API
- **Three block-building strategies** side by side:
  - **Miner** — greedy fill by highest `fee_rate`
  - **AI** — greedy fill by hybrid `final_score` (ML ranker + fee economics + optional latency bonus)
  - **Optimized** — start from the miner block, swap low-priority txs, refill from the pool using AI scores
- **XGBoost models** — `XGBRegressor` (wait-time prediction) and `XGBRanker` (transaction ranking)
- **Streamlit dashboard** — live operations console, block comparison, diagnostics, and model analysis
- **Sequential block simulator** — multi-block chain experiments on a rolling mempool
- **Project presentation** — slide deck in [`ppt/AI-Driven-Block-Creation.pptx`](ppt/AI-Driven-Block-Creation.pptx)

---

## How it works

```mermaid
flowchart LR
    A[mempool.space API] --> B[Live ingestion]
    B --> C[Feature engineering]
    C --> D[XGBRegressor + XGBRanker]
    D --> E[Hybrid scoring]
    E --> F[Block builders]
    F --> G[Miner / AI / Optimized blocks]
    G --> H[Metrics & dashboard]
```

1. Pending transactions are ingested from the public mempool API.
2. Twelve engineered features (fee rate, weight, mempool density, urgency, etc.) are computed per transaction.
3. Pre-trained models score each transaction; a hybrid economic score drives AI block selection.
4. Blocks are packed under a configurable byte limit (default 1 MB) and compared on utility, fill rate, and overlap.

---

## Tech stack

| Layer | Tools |
|-------|-------|
| UI | Streamlit, Plotly |
| ML | XGBoost, scikit-learn, SHAP |
| Data | pandas, NumPy, PyArrow |
| API | requests → mempool.space |

---

## Prerequisites

- **Python 3.10+** (3.11 recommended)
- Internet access (live mempool polling)
- ~2 GB free RAM for the dashboard with ML scoring enabled

Pre-trained model artifacts are included under `saved_models/` so you can run the app without retraining.

---

## Training dataset

The bundled XGBoost models (`regressor.pkl`, `ranker.pkl`, `hybrid_calibrator.pkl`) were trained offline on **`bitcoin_data.parquet`** — historical Bitcoin transactions derived from the Kaggle corpus below.

| Detail | Value |
|--------|-------|
| **Dataset file** | `bitcoin_data.parquet` |
| **Source** | [Crypto ETH BTC Data (Kaggle)](https://www.kaggle.com/datasets/byh850515/crypto-eth-btc-data) |
| **Records (after feature engineering)** | 11,109,873 transactions |
| **Raw columns used** | `fee`, `size`, `weight`, `found_time`, `mined_time` |
| **Processed columns** | `found_at`, `mined_at`, `fee_rate`, `size`, `weight` |
| **Regression target** | `log(1 + waittime)` where `waittime = mined_at − found_at` |
| **Train / test split** | 80 / 20 (`random_state=42`) |
| **Ranker grouping** | 300 s time windows (11,910 groups) |
| **Training date** | 2026-05-29 (see `saved_models/model_metadata.json`) |

At runtime the dashboard uses **live** data from [mempool.space](https://mempool.space); the historical parquet is only used for offline training and optional evaluation on the Model Analysis page.

> **Note:** `bitcoin_data.parquet` is not included in this repository due to size. Download the [Kaggle dataset](https://www.kaggle.com/datasets/byh850515/crypto-eth-btc-data), preprocess it to parquet, and place it at `datasets/bitcoin_data.parquet` to retrain or run offline evaluation.

---

## Presentation

A full project walkthrough is available as a **19-slide** PowerPoint deck:

📎 [`ppt/AI-Driven-Block-Creation.pptx`](ppt/AI-Driven-Block-Creation.pptx)

| Section | Topics covered |
|---------|----------------|
| **Fundamentals** | Blockchain, mempool, miner, and block basics |
| **Problem** | Fee-rate limitations and need for ML-based prioritization |
| **Data & features** | Kaggle `bitcoin_data.parquet`, 12 engineered features |
| **Models** | XGBRegressor (latency) and XGBRanker (learning-to-rank) |
| **Approach** | Miner, AI, and Hybrid Optimized block construction |
| **Architecture** | Live mempool → features → ML → hybrid scoring → dashboard |
| **Results** | Block comparison and up to **16% utility** / **5% efficiency** gains vs. fee-rate baseline |

---

## Installation

```bash
# Clone (after you create the GitHub repo)
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

# Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Run the dashboard

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

### Pages

| Page | Description |
|------|-------------|
| **Main console** (`app.py`) | Live mempool, block building, strategy comparison, optimizer controls |
| **Model Analysis** (`pages/06_Model_Analysis.py`) | Feature importance, framework comparison, publication figure export |

The app loads models from `saved_models/`:

- `regressor.pkl` — latency / wait-time regression
- `ranker.pkl` — learning-to-rank scorer
- `hybrid_calibrator.pkl` — optional hybrid score calibration
- `model_metadata.json` — training stats and feature reference

---

## Retrain models (optional)

To retrain on the same corpus, place **`bitcoin_data.parquet`** at `datasets/bitcoin_data.parquet` (or update `DEFAULT_MEMPOOL_DATASET` in `config.py`), then:

```bash
python training_pipeline.py
```

This writes updated `.pkl` files and `model_metadata.json` into `saved_models/`.

> **Note:** The full `bitcoin_data.parquet` training file is not bundled in this repo. The smaller `datasets/seed_mempool_1m.parquet` (~40 MB) is only an optional seed cache for offline mempool simulation — it is **not** the dataset used to train the saved models.

---

## Project structure

```
blockchain_ai/
├── app.py                    # Main Streamlit dashboard
├── pages/
│   └── 06_Model_Analysis.py  # Model evaluation & paper figures
├── config.py                 # Constants, weights, API settings
├── live_mempool.py           # mempool.space ingestion
├── live_pipeline.py          # Live ML scoring pipeline
├── feature_engineering.py    # 12 model features
├── block_builder.py          # Miner / AI block construction
├── optimizer.py              # Optimized block refinement
├── scoring.py                # Hybrid final_score logic
├── models.py                 # Train / save / load XGBoost models
├── training_pipeline.py      # Offline training entry point
├── blockchain_simulator.py   # Sequential multi-block engine
├── saved_models/             # Pre-trained artifacts
├── datasets/                 # Optional seed / training data
├── paper_figures/            # Exported SVG figures
└── ppt/
    └── AI-Driven-Block-Creation.pptx  # Project presentation
```

---

## Configuration

Key settings live in `config.py`:

- `BLOCK_SIZE_LIMIT` — default 1,000,000 bytes
- `HYBRID_*_WEIGHT` — economic scoring weights for AI selection
- `MEMPOOL_API_BASE` — mempool.space API root
- `MODEL_FEATURES` — canonical 12-feature list used at train and inference time

---

## Research context

This codebase supports work on **AI-assisted pre-consensus block construction** using gradient-boosted learning-to-rank and latency regression. See [`ppt/AI-Driven-Block-Creation.pptx`](ppt/AI-Driven-Block-Creation.pptx) for the project overview.

**Disclaimer:** This is a research prototype. It does not implement proof-of-work, P2P propagation, or full Bitcoin Core policy. It focuses on candidate block construction and optimization before network consensus.

---

## Acknowledgments

KLE Technological University — Department of Computer Science and Engineering.

