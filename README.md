# BLOCKChaiN

Research prototype for Bitcoin candidate-block construction. The main comparison is two strategies:

- **Miner Block** — greedy fill by transaction fee rate, without dependency or conflict rules.
- **AI Block** — the existing legacy XGBoost ranker, a hand-weighted hybrid score, and dependency-aware package selection.

Ancestor fee-rate, hybrid repair, and the pathwidth exact solver remain available under **Research builders**. They are not the primary product. Experimental selectors added during the research runs are not the dashboard AI Block.

**Team:** [Pavan Nagesh](https://github.com/PavanNagesh) · [Sanjana Shetti](https://github.com/sanjanashetti13)

KLE Technological University.

## Problem

A miner wants a valid candidate block with high transaction-fee revenue. Transactions can depend on unconfirmed parents and can conflict when they spend the same output. Selecting by fee rate alone can violate those rules. An exact maximum-fee block, as studied by Meybodi, Goharshady, Hooshmandasl, and Shakiba (Journal of Combinatorial Optimization, 2025, DOI 10.1007/s10878-024-01249-0), is a dependency-conflict knapsack. This repository does not claim to beat that paper.

The active AI model was trained to rank shorter confirmation delay, not to maximize block fees. On the saved synthetic grid it collects about 8% less valid fee than ancestor fee-rate. On two parsed Sipa snapshots the valid-fee gap is larger (57.4% and 64.7%). Those figures are separate experiments. See `docs/FINAL_PROJECT_STATUS.md`.

## Architecture

```text
Snapshot (historical SQLite, synthetic generator, or live mempool)
  -> dependency graph
  -> legacy XGBoost ranker + hybrid final_score
  -> Miner fill, or dependency-aware AI selection
  -> prototype validation (not Bitcoin consensus)
  -> React dashboard
```

The API is FastAPI in `api_server.py`. The dashboard is React and Vite in `frontend/`. An older Streamlit entry point, `app.py`, is still in the tree. Use the API and React app for the demonstration.

## Tech stack

Python 3.11, FastAPI, Uvicorn, pandas, XGBoost, scikit-learn, SQLite. Frontend: React 18, TypeScript, Vite 6, Tailwind.

## Prerequisites

- Python 3.11
- Node.js 20 or newer for the dashboard
- The legacy model files in `saved_models/`: `ranker.pkl`, `regressor.pkl`, `hybrid_calibrator.pkl`
- For the historical dataset view: `data/bitcoin_mempool_2021/mempool.sqlite`

The training parquet named in `saved_models/model_metadata.json` is not required to run the dashboard. It is not bundled.

## Install

From the repository root, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

## Environment variables

Unset variables use the defaults below. Do not put secrets in these names. None of them is a credential.

| Variable | Default | Effect |
|---|---|---|
| `BLOCKCHAIN_AI_MODEL_VERSION` | `legacy` | `v2` loads `saved_models/v2/`. v2 is not marked live-ready. |
| `BLOCKCHAIN_AI_DISABLE_INGEST` | unset | `1` skips live mempool.space calls. Tests set this. |
| `BLOCKCHAIN_AI_DATASET_CACHE` | `data/bitcoin_mempool_2021` | Historical SQLite directory. |
| `BLOCKCHAIN_AI_RESULT_CACHE` | project result cache | Saved block results. |
| `BLOCKCHAIN_AI_EXPERIMENT_DIR` | experiment output dir | Tests set this to empty. |
| `BLOCKCHAIN_AI_OUTCOME_LOG` | unset | Appends an outcome log only when set. |
| `BLOCKCHAIN_AI_SUMMARY_NAME` | `summary.json` | Summary filename for one research export. |

## Start the demo

Terminal 1, repository root:

```powershell
$env:BLOCKCHAIN_AI_DISABLE_INGEST = "1"
python api_server.py
```

The API listens on `http://127.0.0.1:8000`. Health check: `GET /api/health`.

Terminal 2:

```powershell
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` to port 8000.

Leave ingest enabled only when a live mempool.space feed is intended. The historical dataset does not need it.

## What to click

The current Overview page loads a dataset and runs two builders. It does not show the older simulation view or a Research builders panel.

1. Open `http://localhost:5173/`. If that host fails, do not assume `127.0.0.1:5173` is the same binding.
2. Wait until the loaded transaction count matches the imported count. **Run candidate builders** stays disabled until the dataset is loaded.
3. Press **Run candidate builders**. That request builds Miner Block and AI Block on the loaded snapshot. It does not build Ancestor Fee-Rate.
4. Read the status chip. A passing prototype check can show a valid candidate fee. `Invalid selection` or `Candidate invalid` keeps the valid candidate fee at `N/A — candidate invalid`. An attempted raw fee on that card is labeled unvalidated and is not revenue.
5. Open **Comparison**. The page says the paper's 11.34% figure is not a BLOCKChaiN result. The capacity row says the 1,000,000 vB limit is not Bitcoin's consensus weight limit.
6. Open **AI Block**. The note says the ranker target is confirmation delay and that a higher valid fee than ancestor fee-rate has not been demonstrated.

A full historical run is slow. A small synthetic chain is an API check, not a dashboard button. From a second shell, with the API already running:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/freeze/clear -Method POST
$body = @{ n = 8; seed = 44; structure = "deep_chain"; capacity_vb = 2500 } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/api/snapshots/synthetic -Method POST -ContentType "application/json" -Body $body
```

Then `POST /api/blocks/miner`, `POST /api/blocks/ai`, and `POST /api/blocks/dependency-fee` with `{ "block_size_bytes": 2500 }`. Say that those rows are synthetic. Equal fees on that one chain are not a ranking of the methods. On the full historical pool the exact solver stays unsupported and does not invent a fee.

If the page shows an error, confirm the API is on port 8000 and that `GET http://127.0.0.1:8000/api/health` returns. If models are missing, the health or model route reports that. Do not start a second API on the same port.

## Capacity and validation

`config.BLOCK_SIZE_LIMIT` is `1000000` virtual bytes. That matches the 1,000,000 vB figure used in the experiments. It is not a separate claim about Bitcoin's 4,000,000 weight-unit consensus limit. Prototype validation checks duplicates, stored parents, order, conflicts, capacity, and fee reliability for the frozen snapshot. It does not check scripts, signatures, or consensus.

## Tests

```powershell
$env:BLOCKCHAIN_AI_DISABLE_INGEST = "1"
python -m pytest -q -p no:cacheprovider
```

Frontend, from `frontend/`:

```powershell
npx tsc --noEmit -p tsconfig.json
node --experimental-strip-types --test src/freezeView.test.ts src/researchView.test.ts src/cycleView.test.ts
```

## Main research comparison

Do not rerun the large grids for a presentation. Read:

- `docs/AI_BLOCK_CURRENT_IMPLEMENTATION_AUDIT.md`
- `experiment_outputs/ancestor_ai_revenue_gap_diagnostic/REPORT.md`
- `experiment_outputs/adaptive_ai_evaluation/REPORT.md`
- `experiment_outputs/fee_improving_local_search/REPORT.md`
- `docs/EXPERIMENT_RESULTS_AND_LIMITATIONS.md`

The current status, including the 2026-10-25 residual-gap NO-GO, is in `docs/FINAL_PROJECT_STATUS.md`. The 2026-10-21 measurements in that file stay labeled by date. The current AI Block fills the experimental capacity and earns less valid fee than ancestor fee-rate on the synthetic matrix (median about 8% less) and on the two Sipa snapshots that were parsed (1,782,087 versus 4,185,585 satoshis, and 269,424 versus 763,685). That is a different objective, not a comparison with the 2025 paper's mined-block fees.

Reproduce the two-snapshot comparison and the fee-rate mechanism pass from the repository root. The `.xz` files must already be in `data/sipa_mempool/` or the first script downloads them.

```powershell
$env:BLOCKCHAIN_AI_DISABLE_INGEST = "1"
python -u scripts/real_mempool_pilot.py
python -u scripts/delay_vs_fee_mechanism.py
```

Checksums and the reading rules are in `docs/REAL_MEMPOOL_DATA_AUDIT.md` and `docs/FINAL_EXPERIMENT_PROTOCOL.md`.

## Layout

- `api_server.py` — HTTP API
- `frontend/` — React dashboard
- `block_builder.py`, `dependency_selector.py`, `scoring.py`, `models.py` — construction and the legacy model
- `saved_models/` — legacy ranker, regressor, and calibrator
- `data/bitcoin_mempool_2021/` — historical SQLite, when present
- `experiment_outputs/` — saved experiment rows. Do not delete them.
- `docs/` — audits, the experiment protocol, and `docs/FINAL_PROJECT_STATUS.md`

## Limitations

- The legacy ranker's training label is shorter confirmation delay. Offline training age can see confirmation time. Live scoring does not.
- Miner Block can fail the prototype check when parents or conflicts matter. That fee is not valid revenue.
- Fee-improving local search is the research baseline after ancestor fee-rate. It is not the dashboard AI Block. Pair removal stays off. On the small exact study it matches most validated optima and the pre-registered decision is NO-GO for another neighborhood (`experiment_outputs/residual_gap_study/REPORT.md`). It did not clear the 0.1% median bar on the 20,000-transaction pilot.
- The pathwidth solver is a restricted implementation of the paper's pathwidth case. It is not run as an optimum on the full historical pool.
- `app.py` is the older Streamlit console. The presentation path is the API plus the React dashboard.
