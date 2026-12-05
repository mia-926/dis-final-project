from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from results.analyze_results import artwork_metrics, load_distributions, summary_metrics

MODEL_NAMES = [
     "FineTunedTransferClassBaseline_v0_v2_conv4_conv5_1e-05",
    "FineTunedTransferClassBaseline_v0_v2_1e-05",
    "LargeTransferClassBaseline_v0_v2_0.001",
    "Transfer_Baseline_Models/TransferClassBaseline_v0_v2_.001",
    "MultiClass_Baseline_Models/MultiClassBaseline_v0_v2_0.001",
]
BASELINE_NAME = "Training Mean Baseline"


def compare_models(model_names):
    models = {}
    shared = None
    shared_training = None
    for name in model_names:
        training, truth, predictions = load_distributions(name)
        models[name] = (truth, predictions)
        shared = truth.index if shared is None else shared.intersection(truth.index)
        if shared_training is None:
            shared_training = training
        else:
            shared_training = shared_training.loc[shared_training.index.intersection(training.index)]

    if shared is None or shared.empty:
        raise ValueError("The models have no validation paintings in common.")
    if shared_training.empty:
        raise ValueError("The models have no training paintings in common.")

    scores = {}
    for name, (truth, predictions) in models.items():
        human_votes = truth.loc[shared].to_numpy()
        predicted_votes = predictions.loc[shared].to_numpy()
        per_artwork = artwork_metrics(human_votes, predicted_votes)
        scores[name] = summary_metrics(human_votes, predicted_votes, per_artwork)

    baseline = np.tile(shared_training.mean().to_numpy(), (len(shared), 1))
    per_artwork = artwork_metrics(human_votes, baseline)
    scores[BASELINE_NAME] = summary_metrics(human_votes, baseline, per_artwork)

    return pd.DataFrame.from_dict(scores, orient="index").sort_values("JS Divergence"), len(shared)


def plot_comparison(scores, output):
    metrics = [
        "JS Divergence",
        "Distribution Overlap",
        "Tie-Aware Accuracy",
        "Mean Spearman Correlation",
        "Mean Pairwise Ranking Agreement",
    ]
    labels = [name.split("/")[-1] for name in scores.index]
    figure, axes = plt.subplots(len(metrics), 1, figsize=(9, 12))
    for ax, metric in zip(axes, metrics):
        bars = ax.barh(labels, scores[metric])
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.invert_yaxis()
        ax.set_title(metric)
        if metric == "Mean Spearman Correlation":
            ax.set_xlim(-1.18, 1.08)
            ax.axvline(0, color="black", linewidth=0.8)
        else:
            ax.set_xlim(0, 1.08)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    scores, count = compare_models(MODEL_NAMES)
    model_label = "__".join(sorted(Path(name).name for name in MODEL_NAMES))
    if len(model_label) > 160:
        digest = sha256("\n".join(sorted(MODEL_NAMES)).encode()).hexdigest()[:12]
        model_label = f"{model_label[:160]}__{digest}"

    output_dir = Path("results/comparisons")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"model_comparison__{model_label}"
    plot_comparison(scores, f"{output}.png")
    scores.to_csv(f"{output}.csv", index_label="Model")
    print(f"Saved metrics for {count:,} shared validation paintings to {output}.csv")
