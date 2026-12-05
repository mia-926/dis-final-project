#Use this file to compare any number of models
from pathlib import Path
import re
import matplotlib.pyplot as plt
import pandas as pd
from results.analyze_results import ROOT, MODEL_EMOTIONS, RETRIEVAL_EMOTIONS, artwork_metrics, emotion_retrieval, read_predictions
import keras
import numpy as np
from scipy.special import softmax
from data_processing.build_emotion_distributions import get_split
from data_processing.wikiart_processing import load_unique_images
from model.baselines.FineTunedTransferMultiLabelModel import FineTunedTransferMultiLabelModel
from model.baselines.MultiLabelModel import MultiLabelModel
from model.baselines.SingleLabelModel import SingleLabelModel
from model.baselines.TransferMultiLabelModel import TransferMultiLabelModel
from model.latentSpaceModel.latentSpaceModel import latentSpaceModel

# put the path to the all of the model predcition npz files for the ones you want to compare
PREDICTION_PATHS = [
    ROOT / "results/FineTunedTransferClassBaseline_conv4_conv5_v0_v2_relu_20261202_183502_predictions.npz",
    ROOT / "results/TransferClassBaseline_v0_v2_relu_20261202_183502_predictions.npz",
    ROOT / "results/MultiClassBaseline_v0_v2_with_Dense0.001_predictions.npz",
    ROOT / "results/latentSpaceOvernight/20261205_034946/resnet50_minilm_finetuned_predictions.npz",
    ROOT / "results/LargeTransferClassBaseline_v0_v2_relu_20261205_180044_predictions.npz",
]

# Labels shown in the plots, keyed by model name
MODEL_LABELS = {
    "FineTunedTransferClassBaseline_conv4_conv5_v0_v2_relu_20261202_183502": "(A: V4) Fine-tuned ResNet50",
    "TransferClassBaseline_v0_v2_relu_20261202_183502": "(A: V2) Transfer Frozen ResNet50",
    "MultiClassBaseline_v0_v2_with_Dense0.001": "(A: V1) Simple CNN",
    "resnet50_minilm_finetuned": "(B) Latent space model using ResNet50 and MiniLM",
    "LargeTransferClassBaseline_v0_v2_relu_20261205_180044": "(A: V3) Transfer Frozen ResNet101",
}

def model_label(name):
    return MODEL_LABELS.get(name, name)

OUTPUT_DIR = Path("results/comparisons")

# validation: score each model on its own validation predictions (the npz files above)
# test: load each saved model and score it on the held-out test paintings,
#         the same paintings for every model
SPLIT = "test"
TEST_PREDICTION_DIR = ROOT / "results/test_predictions"

# Also compare how well each model finds paintings for each emotion (top-k retrieval)
INCLUDE_RETRIEVAL = True
RETRIEVAL_K = 100

# Make a separate plot for each metric listed here, one bar per model, saved to
# results/comparisons/metrics/.
METRIC_PLOTS = [
    "JS Divergence",
    "Tie-Aware Accuracy",
    "Vote Share@100 Mean",
]

# title and axis labels for the individual plots
METRIC_PLOT_TEXT = {
    "JS Divergence": {
        "title": "Distance between predicted and human emotion distributions",
        "ylabel": "Jensen-Shannon divergence (lower is better)",
        "xlabel": "Model",
    },
    "Tie-Aware Accuracy": {
        "title": "Accuracy",
        "ylabel": "Accuracy",
        "xlabel": "Model",
    },
}

# whether to include the random and training average baselines
# training average baseline just predicts the average training emotion
# vecotr for each artwork
INCLUDE_BASELINES = True

"""
find the saved model for a predictions npz file
returns the model path and the name used for its cached test predictions
"""
def saved_model_path(path):
    name = Path(path).stem.removesuffix("_predictions")
    folders = Path(path).parent.relative_to(ROOT / "results")
    for model_path in (
        ROOT / "model/savedModels" / name / "fold1.keras",
        ROOT / "model/savedModels" / name / "model.keras",
    ):
        if model_path.exists():
            return model_path, name
    model_path = ROOT / "model/savedModels" / folders / f"{name}.keras"
    if model_path.exists():
        return model_path, "_".join((*folders.parts, name))

"""
Predict the test paintings with the given models
"""
def test_predictions(path):
    model_path, cache_name = saved_model_path(path)
    output = TEST_PREDICTION_DIR / f"{cache_name}_predictions.npz"
    if output.exists():
        return output

    paintings = sorted(pd.read_csv(ROOT / "data/artemis_v0/artemis_dataset_release_v0.csv", usecols=["painting"])["painting"].unique())
    pieces = np.array([i for i, painting in enumerate(paintings) if get_split(painting) == "test"])
    images = load_unique_images(paintings)

    model = keras.models.load_model(
        model_path,
        custom_objects={model_class.__name__: model_class for model_class in (
            SingleLabelModel, MultiLabelModel, TransferMultiLabelModel, FineTunedTransferMultiLabelModel,
        )},
        compile=False,
        safe_mode=False,
    )
    test_images = images[pieces]
    #if a latent space model the code computes emotion probabilites from image-text similairty
    if isinstance(model, latentSpaceModel):
        image_vectors = model.imageEncoder.predict(test_images, batch_size=64, verbose=1)
        emotion_vectors = keras.ops.convert_to_numpy(model.textEncoder(model.emotionPrompts, training=False))
        probabilities = softmax(image_vectors @ emotion_vectors.T / model.temperatures["emotion"], axis=1)
        predictions = probabilities[:, [model.allLabels.index(emotion) for emotion in MODEL_EMOTIONS]]
    #if a baseline model, it outputs the probabilites directly
    else:
        predictions = model.predict(test_images, batch_size=64, verbose=1)

    TEST_PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(output, pieces=pieces, predictions=predictions)
    print(f"Saved test predictions for {cache_name} to {output}")
    return output

"""
Score each model on its own validation set, or on the test set
Returns one row per model with metrics sorted
lowest to highest JS divergence
"""
def compare_models(prediction_paths, split=SPLIT):
    scores = {}
    for path in prediction_paths:
        name = Path(path).stem.removesuffix("_predictions")
        if split == "test":
            path = test_predictions(path)
        _, truth, predictions, _ = read_predictions(path)
        model_scores = artwork_metrics(truth.to_numpy(), predictions.to_numpy()).mean()
        scores[name] = {f"{split.capitalize()} Paintings": len(truth), **model_scores}
    return pd.DataFrame.from_dict(scores, orient="index").sort_values("JS Divergence")

"""
Top-k emotion vote share for each model
Returns one row per model plus a Random and a Max row

This metric measures how well the model predictions can work as a search engine.
For each of these 8 emotions (we are not including the “something else” emotion for this evaluation),
we start by sorting the model predictions from highest to lowest for that emotion and take the top 100
From these top 100, we take the average of the predicted value for our searched emotion. 

It also computes the mean across all 8 emotions
"""
def compare_retrieval(prediction_paths, split=SPLIT, k=RETRIEVAL_K):
    rows = {}
    reference = None
    for path in prediction_paths:
        name = Path(path).stem.removesuffix("_predictions")
        if split == "test":
            path = test_predictions(path)
        _, truth, predictions, _ = read_predictions(path)
        table = emotion_retrieval(truth, predictions, k)
        reference, paintings = table, set(truth.index)
        rows[name] = table
    rows = {name: table["Vote Share"] for name, table in rows.items()}
    rows["Random"] = reference["Random Vote Share"]
    rows["Max possible"] = reference["Max Vote Share"]

    # one row per model, columns like Vote Share@100 amusement and Vote Share@100 Mean
    scores = pd.DataFrame(rows).T.add_prefix(f"Vote Share@{k} ")
    models = scores.drop(index=["Random", "Max possible"]).sort_values(f"Vote Share@{k} Mean", ascending=False)
    return pd.concat([models, scores.loc[["Random", "Max possible"]]])

"""
save one horizontal bar chart per metric
each bar shows the model's average score on
test or validation
"""
def plot_comparison(scores, output):
    metrics = [
        "JS Divergence",
        "Tie-Aware Accuracy",
        "Top-2 Accuracy",
        "Top-3 Accuracy",
        "Mean Spearman Correlation",
        "Mean Pairwise Ranking Agreement",
    ]
    metrics = [metric for metric in metrics if metric in scores]
    figure, axes = plt.subplots(len(metrics), 1, figsize=(10, 3 * len(metrics)))
    for ax, metric in zip(axes, metrics):
        bars = ax.barh([model_label(name) for name in scores.index], scores[metric])
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.invert_yaxis()
        ax.set_title(metric)
        ax.set_xlim(0, 1.08)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
    print(f"Saved plot to {output}")


# one fixed color per model
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

"""
Plot Vote Share from the compare_retrieval table: the 8-emotion Mean
and then a group of bars per emotion, and one bar per model in each group, in
model_order. 

Random (dashed) and Max possible (solid) are
drawn as lines across each group, and the Mean group is labeled with its values.
"""
def plot_retrieval(retrieval, k, output, model_order=None, color_order=None):
    import numpy as np

    models = [m for m in (model_order or retrieval.index) if m in retrieval.index and m not in ("Random", "Max possible")]
    color_order = list(color_order or models)
    groups = ["Mean", *RETRIEVAL_EMOTIONS]
    group_width = np.array([1.6] + [0.8] * len(RETRIEVAL_EMOTIONS))
    x = np.array([0, *(1.9 + np.arange(len(RETRIEVAL_EMOTIONS)))])
    width = group_width / len(models)
    columns = [f"Vote Share@{k} {group}" for group in groups]

    figure, ax = plt.subplots(figsize=(14, 6))
    for i, model in enumerate(models):
        offsets = x - group_width / 2 + width * (i + 0.5)
        color = MODEL_COLORS[color_order.index(model) % len(MODEL_COLORS)]
        # a small gap between neighbouring bars
        bars = ax.bar(offsets, retrieval.loc[model, columns], width * 0.9, color=color, label=model_label(model))
        ax.bar_label(bars, labels=[f"{retrieval.loc[model, columns[0]]:.2f}"] + [""] * (len(groups) - 1),
                     padding=2, fontsize=8, color="#333333")
    for row, style in (("Random", "--"), ("Max possible", "-")):
        ax.hlines(retrieval.loc[row, columns], x - group_width / 2 - 0.02, x + group_width / 2 + 0.02,
                  colors="#555555", linestyles=style, linewidth=1.5, label=row)
    ax.axvline(1.15, color="#cccccc", linewidth=1)  # separates the Mean group
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"Vote Share@{k}")
    ax.set_title(f"Mean human vote share for each emotion in each model's top {k} paintings")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(x, groups)

    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    figure.tight_layout(rect=(0, 0.06 + 0.04 * ((len(labels) + 1) // 2), 1, 1))
    figure.savefig(output, dpi=150)
    plt.close(figure)
    print(f"Saved plot to {output}")


# metrics where a lower value is better, noted in the single-metric plot titles
LOWER_IS_BETTER = {"JS Divergence", "KL Divergence", "Cross Entropy", "MAE", "MSE"}

"""
The two baselines we are using to judge our mode performance are:
- Training average: the mean emotion distribution of the training paintings
- Random: a random distribution per painting
Returns one row per baseline with the same columns as compare_models.
"""
def baseline_scores(truth):
    import numpy as np
    from data_processing.build_emotion_distributions import get_split

    columns = ["painting", "emotion"]
    v0 = pd.read_csv(ROOT / "data/artemis_v0/artemis_dataset_release_v0.csv", usecols=columns)
    v2 = pd.read_csv(ROOT / "data/artemis_v2/Contrastive.csv", usecols=columns)
    votes = pd.concat([v0, v2[v2["painting"].isin(set(v0["painting"]))]], ignore_index=True)
    split = {painting: get_split(painting) for painting in votes["painting"].unique()}
    train = votes[votes["painting"].map(split) == "train"]
    counts = pd.crosstab(train["painting"], train["emotion"])[MODEL_EMOTIONS]
    training_average = counts.div(counts.sum(axis=1), axis=0).mean().to_numpy()

    n = len(truth)
    predictions = {
        "Training average": np.tile(training_average, (n, 1)),
        "Random": np.random.default_rng(2026).dirichlet(np.ones(len(MODEL_EMOTIONS)), n),
    }
    return pd.DataFrame({
        name: artwork_metrics(truth.to_numpy(), prediction).mean()
        for name, prediction in predictions.items()
    }).T

"""
Plot one metric as a bar per model
"""
def plot_metric(table, metric, output, model_order=None, color_order=None, references=None):
    models = list(model_order or table.index)
    color_order = list(color_order or models)
    values = table.loc[models, metric]

    import textwrap

    figure, ax = plt.subplots(figsize=(max(6, 1.6 * len(models) + 2.5), 5))
    bars = ax.bar(
        # long labels are wrapped onto several lines under their bar
        [textwrap.fill(model_label(model), 18) for model in models], values, width=0.7,
        color=[MODEL_COLORS[color_order.index(model) % len(MODEL_COLORS)] for model in models],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color="#333333")

    top = values.max()
    if references:
        for label, (value, style) in references.items():
            ax.axhline(value, color="#555555", linestyle=style, linewidth=1.5, label=f"{label} ({value:.3f})")
            top = max(top, value)
        # outside the plot, so it never covers the lines
        ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_ylim(0, top * 1.15)

    # title and axis labels from METRIC_PLOT_TEXT, defaults otherwise
    text = METRIC_PLOT_TEXT.get(metric, {})
    ax.set_title(text.get("title", f"{metric} (lower is better)" if metric in LOWER_IS_BETTER else metric))
    ax.set_ylabel(text.get("ylabel", metric))
    if "xlabel" in text:
        ax.set_xlabel(text["xlabel"])
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=9)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    scores = compare_models(PREDICTION_PATHS)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_test" if SPLIT == "test" else ""
    plot_comparison(scores, OUTPUT_DIR / f"comparison{suffix}.png")
    output = OUTPUT_DIR / f"comparison_metrics{suffix}.csv"
    scores.to_csv(output, index_label="Model")
    print(f"Saved metrics for {len(scores)} models to {output}")

    retrieval = None
    if INCLUDE_RETRIEVAL:
        retrieval = compare_retrieval(PREDICTION_PATHS)
        # same model order as the comparison metrics: lowest to highest JS divergence
        retrieval = retrieval.loc[[*scores.index, "Random", "Max possible"]]
        output = OUTPUT_DIR / f"retrieval_metrics_k{RETRIEVAL_K}{suffix}.csv"
        retrieval.to_csv(output, index_label="Model")
        print(retrieval[[f"Vote Share@{RETRIEVAL_K} Mean"]].round(3).to_string())
        print(f"Saved retrieval metrics to {output}")
        plot_retrieval(
            retrieval, RETRIEVAL_K, OUTPUT_DIR / f"retrieval_comparison_k{RETRIEVAL_K}{suffix}.png",
            model_order=list(scores.index),
            color_order=[Path(path).stem.removesuffix("_predictions") for path in PREDICTION_PATHS],
        )

    # Training average and Random, scored on the first model's paintings
    # (on the test split these are the same paintings for every model)
    baselines = None
    if INCLUDE_BASELINES:
        first = PREDICTION_PATHS[0]
        _, truth, _, _ = read_predictions(test_predictions(first) if SPLIT == "test" else first)
        baselines = baseline_scores(truth)
        output = OUTPUT_DIR / f"baseline_metrics{suffix}.csv"
        baselines.to_csv(output, index_label="Baseline")
        print(f"Saved baseline metrics to {output}")

    # one plot per metric in METRIC_PLOTS, models in the same JS divergence order
    if METRIC_PLOTS:
        table = scores if retrieval is None else scores.join(retrieval)
        (OUTPUT_DIR / "metrics").mkdir(exist_ok=True)
        for metric in METRIC_PLOTS:
            if metric not in table:
                print(f"Skipping '{metric}': not a column in the comparison"
                      f"{'' if INCLUDE_RETRIEVAL else ' (retrieval metrics need INCLUDE_RETRIEVAL = True)'}")
                continue
            if retrieval is not None and metric in retrieval:
                references = {row: (retrieval.loc[row, metric], style)
                              for row, style in (("Random", "--"), ("Max possible", "-"))}
            elif baselines is not None and metric in baselines:
                references = {row: (baselines.loc[row, metric], style)
                              for row, style in (("Training average", ":"), ("Random", "--"))}
            else:
                references = None
            filename = re.sub(r"[^a-z0-9]+", "_", metric.lower()).strip("_")
            plot_metric(
                table, metric, OUTPUT_DIR / "metrics" / f"{filename}{suffix}.png",
                model_order=list(scores.index),
                color_order=[Path(path).stem.removesuffix("_predictions") for path in PREDICTION_PATHS],
                references=references,
            )
