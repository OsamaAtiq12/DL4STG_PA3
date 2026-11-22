"""Shared paths and training settings for AI651 Assignment 3."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
CKPT = OUT / "checkpoints"

SEED = 2026
N_NODES = 716
HISTORY = 8
HORIZON = 4
HIDDEN = 32
EMBED_DIM = 10
KERNEL = 3
BATCH_SIZE = 128
EPOCHS = 40
PATIENCE = 8
LR = 1e-3
ALPHA = 0.5
GRAD_CLIP = 5.0

# PeMS flow in LargeST is an interval vehicle count. Summation keeps
# vehicles per 15 minutes. prepare_data.py records the observed range
# and will refuse to continue if that interpretation is implausible.
AGGREGATION = "sum"
