#Use this file to analyze a training results npz file
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.special import rel_entr, xlogy
from scipy.stats import spearmanr
from data_processing.build_emotion_distributions import EMOTIONS, get_split

ROOT = Path(__file__).resolve().parents[1]
PREDICTION_PATH = ROOT / "results/MultiClassBaseline_v0_v2_relu_20261202_183502_predictions.npz"
MODEL_EMOTIONS = sorted(EMOTIONS)

"""
loads model predictions and matches them to human 
emotion votes by artwork

combine ArtEmis v0 and v2 votes, convert counts to proportions, 
and align the emotion columns with the model's training order
"""
def read_predictions(path):
    with np.load(path) as data:
        pieces = data["pieces"]
        predictions = data["predictions"]

    columns = ["painting", "emotion"]
    #loads original artemis data
    v0 = pd.read_csv(ROOT / "data/artemis_v0/artemis_dataset_release_v0.csv", usecols=columns)
    #loads artemis 2 data
    v2 = pd.read_csv(ROOT / "data/artemis_v2/Contrastive.csv", usecols=columns)
    # Training assigns image IDs using sorted ArtEmis v0 painting names.
    paintings = np.sort(v0["painting"].unique())
    names = paintings[pieces]

    votes = pd.concat([v0, v2], ignore_index=True)
    counts = pd.crosstab(votes["painting"], votes["emotion"]).loc[names, MODEL_EMOTIONS]
    totals = counts.sum(axis=1)
    truth = counts.div(totals, axis=0)

    # trainModel leaves paintings without validation predictions as NaN
    valid = np.isfinite(predictions).all(axis=1)
    predicted = pd.DataFrame(predictions[valid], index=truth.index[valid], columns=MODEL_EMOTIONS)
    return truth.loc[~valid], truth.loc[valid], predicted, totals.loc[valid]


"""
Calculates the spearman of given true and predicted labels
The spearman is a metric to tell us how closely the model
and humans rank the emotions for each artwork
"""
def spearman_per_artwork(truth, predicted):
    correlations = np.full(len(truth), np.nan)
    # Spearman is undefined when either row is constant
    valid = (np.ptp(truth, axis=1) > 0) & (np.ptp(predicted, axis=1) > 0)
    for i in np.flatnonzero(valid):
        correlations[i] = spearmanr(truth[i], predicted[i]).statistic
    return correlations

"""
Compute evaluation metrics for each artwork

Rank the model's top emotion by its share of human votes, giving
tied emotions the same rank. 
Clips predictions for the log based metrics to avoid taking the log 
of zero
"""
def artwork_metrics(truth, predicted):
    choice = predicted.argmax(axis=1)
    human_share = truth[np.arange(len(truth)), choice]
    # Competition rank includes all ties at the cutoff.
    human_rank = 1 + (truth > human_share[:, None]).sum(axis=1)
    safe_predicted = np.clip(predicted, 1e-10, 1)
    error = predicted - truth

    return pd.DataFrame({
        "Standard Accuracy": truth.argmax(axis=1) == choice,
        "Tie-Aware Accuracy": human_rank == 1,
        "Top-2 Accuracy": (human_rank <= 2) & (human_share > 0),
        "Top-3 Accuracy": (human_rank <= 3) & (human_share > 0),
        "JS Divergence": jensenshannon(truth, predicted, axis=1, base=2) ** 2,
        "Mean Spearman Correlation": spearman_per_artwork(truth, predicted),
        "KL Divergence": rel_entr(truth, safe_predicted).sum(axis=1),
        "Cross Entropy": -xlogy(truth, safe_predicted).sum(axis=1),
        "MAE": np.abs(error).mean(axis=1),
        "MSE": (error ** 2).mean(axis=1),
    })


"""
Emotion retrieval: for each emotion, take the k paintings the model
scores highest for that emotion and measure the Vote Share, the mean
share of human votes for that emotion across the k

Random is what k randomly chosen paintings would score on average, and
Max is the best any model could score on these paintings.

"something else" is left out because it is not a meaningful search.
The last row, Mean, averages the 8 emotions.
"""
RETRIEVAL_EMOTIONS = [emotion for emotion in MODEL_EMOTIONS if emotion != "something else"]

def emotion_retrieval(truth, predicted, k=100, emotions=RETRIEVAL_EMOTIONS):
    rows = {}
    for emotion in emotions:
        top = predicted[emotion].nlargest(k).index
        best = truth[emotion].nlargest(k).index
        rows[emotion] = {
            "Vote Share": truth.loc[top, emotion].mean(),
            "Random Vote Share": truth[emotion].mean(),
            "Max Vote Share": truth.loc[best, emotion].mean(),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.loc["Mean"] = table.mean()
    return table


"""
return the share of paintings where each emotion ranks first
"""
def dominant_shares(distributions):
    winners = distributions.eq(distributions.max(axis=1), axis=0)
    return winners.div(winners.sum(axis=1), axis=0).mean()

"""
Save four bar charts comparing human votes and model predictions
"""
def save_plots(output, truth, predicted):
    error = predicted - truth
    mean = pd.DataFrame({"Human": truth.mean(), "Model": predicted.mean()})
    dominant = pd.DataFrame({"Human": dominant_shares(truth), "Model": dominant_shares(predicted)})
    plots = [
        ("mean_distributions", mean, "Mean emotion probability"),
        ("dominant_distributions", dominant, "Proportion of artworks"),
        ("class_error", error.abs().mean(), "Mean absolute error"),
        ("prediction_bias", error.mean() * 100, "Mean error (percentage points)"),
    ]
    for filename, values, label in plots:
        ax = values.plot.barh(figsize=(8, 4), xlabel=label)
        ax.figure.tight_layout()
        ax.figure.savefig(output / f"{filename}.png", dpi=150)
        plt.close(ax.figure)


def main(path):
    _, truth, predicted, _ = read_predictions(path)
    name = Path(path).stem.removesuffix("_predictions")
    output = Path("results/analysis") / name
    output.mkdir(parents=True, exist_ok=True)

    scores = artwork_metrics(truth.to_numpy(), predicted.to_numpy())
    summary = scores.mean().to_frame().T
    summary.index = [name]
    summary.to_csv(output / "metrics.csv")

    scores.index = truth.index
    scores = scores.rename(columns={
        "Mean Spearman Correlation": "Spearman Correlation",
        "Mean Pairwise Ranking Agreement": "Pairwise Ranking Agreement",
    })
    # sort from low to high JS Divergence
    scores.sort_values("JS Divergence").to_csv(output / "per_artwork_metrics.csv")
    save_plots(output, truth, predicted)
    print(f"Analyzed {len(truth):,} paintings. Saved CSVs and plots to {output}")


if __name__ == "__main__":
    main(PREDICTION_PATH)
