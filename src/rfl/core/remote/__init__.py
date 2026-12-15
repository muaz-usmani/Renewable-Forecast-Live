"""Thin ClearML layer: run the stage-2 fine-tuning (rfl.core.finetune) on a ClearML agent.

    upload_data  data/benchmark -> ClearML dataset (once per data version)
    launch       queue a fine-tuning run (local machine)
    task         what the agent runs: dataset -> rfl.core.finetune -> artifacts and plots
    fetch        artifacts -> data/finetune and data/predictions (local machine)

The fine-tuning code itself is unchanged; it only calls the Progress hooks
metric() and saved(), which this layer forwards to ClearML.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repository root
PROJECT = "Renewable-Forecast-Live"
DATASET_NAME = "benchmark"
