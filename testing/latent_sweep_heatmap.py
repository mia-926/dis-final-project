"""
Heatmaps of validation contrastive loss for the latent space model sweeps
"""
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results/latentSweep"
HISTORY_DIR = ROOT / "results/LatentSpace_Models"
TITLES = {
    "latentSpaceModelv1_c0.07_e0.1": "Latent Space Model LR x Emotion Loss Weight Sweep",
}
RUN_NAME = re.compile(r"latentSpaceModel(v\d)_c([\d.]+)_e([\d.]+)_lr([\d.e-]+)_w([\d.]+)_history\.pkl")


def load_runs():
    rows = []
    for path in sorted(HISTORY_DIR.glob("latentSpaceModelv*_history.pkl")):
        match = RUN_NAME.fullmatch(path.name)
        if match is None:
            continue
        sweep, contrastive_temperature, emotion_temperature, lr, weight = match.groups()
        with open(path, "rb") as file:
            history = pickle.load(file)[0]
        best = np.argmin(history["val_loss"])
        rows.append({
            "sweep": sweep,
            "temperatures": f"c{contrastive_temperature}_e{emotion_temperature}",
            "lr": float(lr),
            "weight": float(weight),
            "val_contrastive_loss": history["val_contrastive_loss"][best],
        })
    return pd.DataFrame(rows)


def plot_heatmap(runs, name):
    grid = runs.pivot(index="lr", columns="weight", values="val_contrastive_loss")

    plt.figure()
    plt.imshow(grid.to_numpy())
    plt.colorbar(label="val_contrastive_loss")
    for i in range(len(grid.index)):
        for j in range(len(grid.columns)):
            plt.text(j, i, f"{grid.iloc[i, j]:.3f}", ha="center", va="center", color="w")
    plt.xticks(range(len(grid.columns)), grid.columns)
    plt.yticks(range(len(grid.index)), grid.index)
    plt.xlabel("Emotion loss weight")
    plt.ylabel("Learning rate")
    plt.title(TITLES.get(name, f"{name} val_contrastive_loss"))
    plt.savefig(OUTPUT_DIR / f"{name}_contrastive_loss.png")
    plt.close()
    print(f"Saved plot to {OUTPUT_DIR / f'{name}_contrastive_loss.png'}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    for (sweep, temperatures), sweep_runs in runs.groupby(["sweep", "temperatures"]):
        plot_heatmap(sweep_runs, f"latentSpaceModel{sweep}_{temperatures}")


if __name__ == "__main__":
    main()
