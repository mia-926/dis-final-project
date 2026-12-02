from glob import escape, glob
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import rankdata

RESULTS_DIR = "results"
DATA_DIR = "data/artemis_v0"
MODEL_NAME = "MultiClassBaseline_v0_v2_0.001"


def prediction_path(model_name):
    if model_name.endswith(".npz"):
        return model_name
    filename = f"{model_name}_predictions.npz"
    path = f"{RESULTS_DIR}/{filename}"
    if os.path.isfile(path):
        return path
    matches = glob(f"{RESULTS_DIR}/**/{escape(filename)}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {RESULTS_DIR}/.")
    if len(matches) > 1:
        raise ValueError(f"Multiple prediction files found for {model_name}: {', '.join(sorted(matches))}")
    return matches[0]


def load_distributions(model_name, mapping_path=f"{DATA_DIR}/unique_images_224_names.pkl",
                       *, include_vote_counts=False):
    with open(mapping_path, "rb") as file:
        painting_names = np.asarray(pickle.load(file))

    with np.load(prediction_path(model_name)) as data:
        names = painting_names[data["pieces"]]
        predictions = data["predictions"]

    columns = ["painting", "emotion"]
    v0 = pd.read_csv(f"{DATA_DIR}/artemis_dataset_release_v0.csv", usecols=columns)
    v2 = pd.read_csv("data/artemis_v2/Contrastive.csv", usecols=columns)
    votes = pd.concat([v0, v2], ignore_index=True)
    votes = votes[votes["painting"].isin(names)]

    counts = pd.crosstab(votes["painting"], votes["emotion"]).sort_index(axis=1)
    truth = counts.div(counts.sum(axis=1), axis=0).loc[names]

    # prediction file uses NaN rows for paintings in train
    validation = np.isfinite(predictions).all(axis=1)
    predicted = pd.DataFrame(
        predictions[validation], index=names[validation], columns=truth.columns
    )
    if include_vote_counts:
        return truth.loc[~validation], truth.loc[validation], predicted, counts.sum(axis=1)
    return truth.loc[~validation], truth.loc[validation], predicted


def dominant_weights(values):
    top = np.isclose(values, values.max(axis=1, keepdims=True))
    return top / top.sum(axis=1, keepdims=True)


def plot_distributions(training, validation, predictions, dominant=False):
    distributions = {
        "Training": training,
        "Validation": validation,
        "Predictions": predictions,
    }
    if dominant:
        for name, distribution in distributions.items():
            shares = dominant_weights(distribution.to_numpy())
            distributions[name] = pd.DataFrame(shares, columns=distribution.columns)
        title = "Tie-aware dominant emotion distributions"
        ylabel = "Proportion of artworks"
    else:
        title = "Mean emotion distributions"
        ylabel = "Mean emotion probability"

    means = pd.DataFrame({name: dist.mean() for name, dist in distributions.items()})
    ax = means.plot.bar(figsize=(12, 5))
    ax.set(title=title, ylabel=ylabel, xlabel="Emotion")
    ax.tick_params(axis="x", labelrotation=45)
    return ax.figure


def plot_class_error(validation, predictions):
    error = (predictions - validation).abs().mean()
    ax = error.plot.barh(figsize=(10, 5))
    ax.set(title="Prediction error by emotion", xlabel="Mean absolute error")
    return ax.figure


def plot_prediction_bias(validation, predictions):
    bias = (predictions - validation).mean() * 100
    ax = bias.plot.barh(figsize=(10, 5), color=np.where(bias > 0, "tab:orange", "tab:blue"))
    ax.axvline(0, color="black", linewidth=1)
    ax.set(title="Prediction bias by emotion", xlabel="Mean error (percentage points)")
    return ax.figure


def spearman_per_artwork(truth, predicted):
    #Correlate emotion ranks within each painting using average ranks for ties
    truth_ranks = rankdata(truth, axis=1)
    predicted_ranks = rankdata(predicted, axis=1)
    truth_ranks -= truth_ranks.mean(axis=1, keepdims=True)
    predicted_ranks -= predicted_ranks.mean(axis=1, keepdims=True)
    numerator = (truth_ranks * predicted_ranks).sum(axis=1)
    denominator = np.linalg.norm(truth_ranks, axis=1) * np.linalg.norm(predicted_ranks, axis=1)
    # A constant distribution has no rank variance, so its correlation is undefined
    return np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0
    )


def pairwise_agreement_per_artwork(truth, predicted):
    #Score each strict human preference once, with half credit for model ties
    left, right = np.triu_indices(truth.shape[1], k=1)
    human_order = np.sign(truth[:, left] - truth[:, right])
    model_order = np.sign(predicted[:, left] - predicted[:, right])
    ordered = human_order != 0
    pair_count = ordered.sum(axis=1)
    correct = (ordered & (human_order == model_order)).sum(axis=1)
    model_ties = (ordered & (model_order == 0)).sum(axis=1)
    credit = correct + 0.5 * model_ties
    return np.divide(
        credit, pair_count, out=np.full_like(credit, np.nan), where=pair_count > 0
    )


def artwork_metrics(truth, predicted):
    true_entropy = -(truth * np.log2(np.clip(truth, 1e-10, 1))).sum(axis=1)
    predicted_entropy = -(predicted * np.log2(np.clip(predicted, 1e-10, 1))).sum(axis=1)
    return pd.DataFrame({
        "JS Divergence": jensenshannon(truth, predicted, axis=1, base=2) ** 2,
        "Distribution Overlap": np.minimum(truth, predicted).sum(axis=1),
        "Spearman Correlation": spearman_per_artwork(truth, predicted),
        "Pairwise Ranking Agreement": pairwise_agreement_per_artwork(truth, predicted),
        "True Entropy": true_entropy,
        "Predicted Entropy": predicted_entropy,
    })


def summary_metrics(truth, predicted, per_artwork):
    rows = np.arange(len(truth))
    choice = predicted.argmax(axis=1)
    winners = dominant_weights(truth) > 0
    single_winner = winners.sum(axis=1) == 1
    correct = winners[rows, choice]
    log_truth = np.log(np.clip(truth, 1e-10, 1))
    log_predicted = np.log(np.clip(predicted, 1e-10, 1))
    error = predicted - truth
    return {
        "Standard Accuracy": (truth.argmax(axis=1) == choice).mean(),
        "Tie-Aware Accuracy": correct.mean(),
        "Both-Sides Tie-Aware Accuracy": (winners * dominant_weights(predicted)).sum(axis=1).mean(),
        "Unambiguous Accuracy": correct[single_winner].mean() if single_winner.any() else np.nan,
        "Human Agreement": truth[rows, choice].mean(),
        "Distribution Overlap": per_artwork["Distribution Overlap"].mean(),
        "JS Divergence": per_artwork["JS Divergence"].mean(),
        "Mean Spearman Correlation": per_artwork["Spearman Correlation"].mean(),
        "Paintings with Defined Spearman": per_artwork["Spearman Correlation"].count(),
        "Mean Pairwise Ranking Agreement": per_artwork["Pairwise Ranking Agreement"].mean(),
        "Paintings with Defined Pairwise Agreement": per_artwork["Pairwise Ranking Agreement"].count(),
        "KL Divergence": (truth * (log_truth - log_predicted)).sum(axis=1).mean(),
        "Cross Entropy": -(truth * log_predicted).sum(axis=1).mean(),
        "MAE": np.abs(error).mean(),
        "MSE": (error ** 2).mean(),
        "Entropy MAE": (per_artwork["True Entropy"] - per_artwork["Predicted Entropy"]).abs().mean(),
    }


def save_metrics(output, model_name, training, validation, predictions):
    truth = validation.to_numpy()
    predicted = predictions.to_numpy()
    baseline = np.tile(training.mean().to_numpy(), (len(truth), 1))
    per_artwork = artwork_metrics(truth, predicted)
    per_artwork.index = validation.index.rename("painting")
    per_artwork.sort_values("JS Divergence").to_csv(f"{output}/per_artwork_metrics.csv")

    metrics = pd.DataFrame.from_dict({
        model_name: summary_metrics(truth, predicted, per_artwork),
        "Naive Baseline": summary_metrics(truth, baseline, artwork_metrics(truth, baseline)),
    }, orient="index")
    metrics.to_csv(f"{output}/metrics.csv")


def main(model_name=MODEL_NAME):
    training, validation, predictions = load_distributions(model_name)
    output = f"{RESULTS_DIR}/analysis/{model_name}"
    os.makedirs(output, exist_ok=True)
    save_metrics(output, model_name, training, validation, predictions)

    plots = {
        "class_error": plot_class_error(validation, predictions),
        "prediction_bias": plot_prediction_bias(validation, predictions),
        "dominant_distributions": plot_distributions(training, validation, predictions, dominant=True),
        "mean_distributions": plot_distributions(training, validation, predictions),
    }
    for name, figure in plots.items():
        figure.tight_layout()
        figure.savefig(f"{output}/{name}.png", dpi=200)
        plt.close(figure)
    print("Saved plots and CSVs to", output)


if __name__ == "__main__":
    main()
