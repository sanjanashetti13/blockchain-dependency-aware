"""Keep API tests off the public mempool network."""

from __future__ import annotations

import os

os.environ["BLOCKCHAIN_AI_DISABLE_INGEST"] = "1"
os.environ["BLOCKCHAIN_AI_EXPERIMENT_DIR"] = ""
