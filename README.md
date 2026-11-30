# BLOCKChaiN

Dependency-aware Bitcoin block construction. The dashboard freezes a mempool, builds candidate blocks that respect parent relationships and conflicts, and uses XGBoost to score transactions and rank fee-improving moves.

**Team:** [Pavan Nagesh](https://github.com/PavanNagesh) · [Sanjana Shetti](https://github.com/sanjanashetti13)

KLE Technological University.

## What it does

- Pulls a live mempool and freezes one snapshot for every builder.
- Builds a **strict fee-rate** block, then closes each selected transaction with its in-snapshot ancestors.
- Builds a **dependency-aware knapsack** block from ancestor packages, charging a shared parent once.
- Builds an **improved AI** block: ancestor fee-rate selection, fee-improving local search, and an XGBoost ranker that orders candidate moves toward higher fee.
- Checks each candidate for parent order, conflicts, capacity, and reliable fees before the dashboard reports it.

## Stack

Python 3.11, FastAPI, Uvicorn, pandas, XGBoost, scikit-learn. The dashboard is React, TypeScript, and Vite.

## Setup

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

Trained models used by the API are already in `saved_models/` and `experiments/ml_local_search/artifacts/`.

## Run

Terminal 1, project root:

```powershell
python -m uvicorn api_server:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```powershell
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The API is [http://127.0.0.1:8000](http://127.0.0.1:8000).

Set `BLOCKCHAIN_AI_DISABLE_INGEST=1` before starting the API when you want the dashboard without a live mempool connection. A synthetic snapshot is available from the API at `POST /api/snapshots/synthetic`.
