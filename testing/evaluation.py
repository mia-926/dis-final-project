# Compares the model's predicted emotion vectors to the human ones from emotion_distributions.csv.
# Uses JS similarity (main score), cosine similarity, and whether the top emotion matches.
#
# Usage (from repo root):
#   python3 -m testing.evaluation                        -> just the baselines
#   python3 -m testing.evaluation preds.csv --name MyModel
#   python3 -m testing.evaluation results/path/MyModel_predictions.npz

import argparse
import csv
from pathlib import Path

import numpy as np

from data_processing.build_emotion_distributions import EMOTIONS, EMOTION_COLUMNS, load_emotion_distributions

results_dir = Path(__file__).parent.parent / "results"


def js_similarity(truth, pred):
    # 1 - JS distance, between 0 and 1 (1 = same distribution)
    m = (truth + pred) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_truth = np.where(truth > 0, truth * np.log2(truth / m), 0).sum(axis=1)
        kl_pred = np.where(pred > 0, pred * np.log2(pred / m), 0).sum(axis=1)
    js = (kl_truth + kl_pred) / 2
    return 1 - np.sqrt(np.clip(js, 0, 1))


def cosine_similarity(truth, pred):
    dot = (truth * pred).sum(axis=1)
    return dot / (np.linalg.norm(truth, axis=1) * np.linalg.norm(pred, axis=1))


def top_emotion_correct(truth, pred):
    # counts as correct if the model's top emotion is tied for first in the human votes
    pred_top = np.argmax(pred, axis=1)
    truth_at_pred_top = truth[np.arange(len(truth)), pred_top]
    return np.isclose(truth_at_pred_top, truth.max(axis=1))


def get_scores(truth, pred):
    return {
        "js": js_similarity(truth, pred),
        "cosine": cosine_similarity(truth, pred),
        "top": top_emotion_correct(truth, pred),
    }


def write_predictions(names, probs, path):
    # use this to save the model output (probs should be shape (N, 9) in EMOTIONS order)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["painting"] + EMOTION_COLUMNS)
        for name, row in zip(names, probs):
            writer.writerow([name] + [round(float(p), 6) for p in row])


def load_predictions(path):
    preds = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            preds[row["painting"]] = [float(row[c]) for c in EMOTION_COLUMNS]
    return preds


def print_results(results):
    print(f"\n{'':30}{'JS':>8}{'Cosine':>10}{'Top correct':>14}")
    for name, s in results.items():
        print(f"{name:30}{s['js'].mean():8.3f}{s['cosine'].mean():10.3f}{s['top'].mean() * 100:13.1f}%")


def print_by_emotion(truth, scores):
    true_top = np.argmax(truth, axis=1)
    print(f"\nBy main human emotion:\n{'':16}{'Count':>7}{'JS':>8}{'Cosine':>10}{'Top correct':>14}")
    for i, emotion in enumerate(EMOTIONS):
        rows = true_top == i
        if rows.sum() == 0:
            continue
        print(f"{emotion:16}{rows.sum():7}{scores['js'][rows].mean():8.3f}"
              f"{scores['cosine'][rows].mean():10.3f}{scores['top'][rows].mean() * 100:13.1f}%")


def print_confusion(truth, pred):
    # rows = main human emotion, cols = model's top emotion, in % of each row
    # (ties in the human votes just go to the first emotion in the list)
    matrix = np.zeros((9, 9))
    np.add.at(matrix, (np.argmax(truth, axis=1), np.argmax(pred, axis=1)), 1)
    matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) * 100

    print("\nConfusion matrix (% of row):")
    print(" " * 16 + "".join(f"{c[:6]:>8}" for c in EMOTION_COLUMNS))
    for emotion, row in zip(EMOTIONS, matrix):
        print(f"{emotion:16}" + "".join(f"{v:8.1f}" for v in row))


def save_per_painting(path, names, n_annotators, truth, pred, scores):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["painting", "n_annotators", "js", "cosine", "top_correct", "true_top", "pred_top"]
                        + ["true_" + c for c in EMOTION_COLUMNS] + ["pred_" + c for c in EMOTION_COLUMNS])
        for i in range(len(names)):
            writer.writerow([names[i], n_annotators[i], round(scores["js"][i], 4), round(scores["cosine"][i], 4),
                             scores["top"][i], EMOTIONS[np.argmax(truth[i])], EMOTIONS[np.argmax(pred[i])]]
                            + [round(p, 4) for p in truth[i]] + [round(p, 4) for p in pred[i]])


def evaluate(preds_path=None, name="Model", split=None, out_dir=results_dir):
    pred = None
    if preds_path and Path(preds_path).suffix.lower() == ".npz":
        from results.analyze_results import load_distributions

        if split not in (None, "validation"):
            raise ValueError("Current training .npz files contain validation predictions. Use --split validation.")
        split = "validation"
        training, validation, predictions, counts = load_distributions(
            str(preds_path), include_vote_counts=True
        )
        names = validation.index.to_numpy()
        n_annotators = counts.loc[names].to_numpy()
        train_truth = training[EMOTIONS].to_numpy()
        truth = validation[EMOTIONS].to_numpy()
        pred = predictions[EMOTIONS].to_numpy()
        if name == "Model":
            name = Path(preds_path).stem.removesuffix("_predictions")
    else:
        split = split or "test"
        if split == "validation":
            raise ValueError("Use a training .npz file for validation.")
        names, truth, n_annotators = load_emotion_distributions(split=split)
        _, train_truth, _ = load_emotion_distributions(split="train")

    if preds_path and pred is None:
        preds = load_predictions(preds_path)

        # match predictions to paintings by name
        found = np.array([n in preds for n in names])
        if not found.all():
            print(f"Warning: {(~found).sum()} paintings have no prediction, skipping them")
        extra = len(set(preds) - set(names))
        if extra:
            print(f"Warning: {extra} predictions aren't in the {split} set, ignoring them")
        names, truth, n_annotators = names[found], truth[found], n_annotators[found]

        pred = np.clip(np.array([preds[n] for n in names]), 0, None)
        if np.abs(pred.sum(axis=1) - 1).max() > 1e-3:
            print("Warning: some predictions don't sum to 1, normalizing")
        pred = pred / pred.sum(axis=1, keepdims=True)

    print(f"Evaluating on {len(names)} {split} paintings")
    # baselines so the scores mean something. "dataset average" is the one to beat
    n = len(names)
    rng = np.random.default_rng(2026)
    average_name = "Dataset average (to beat)"
    average_pred = np.tile(train_truth.mean(axis=0), (n, 1))
    baselines = {
        "Ground truth (sanity check)": truth,
        average_name: average_pred,
        "Uniform": np.full((n, 9), 1 / 9),
        "Random": rng.dirichlet(np.ones(9), n),
    }

    results = {}
    if pred is not None:
        results[name] = get_scores(truth, pred)
    for baseline_name, baseline_pred in baselines.items():
        results[baseline_name] = get_scores(truth, baseline_pred)
    print_results(results)

    if pred is None:
        return None

    print_by_emotion(truth, results[name])
    print_confusion(truth, pred)

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{name}_per_painting.csv"
    save_per_painting(out_path, names, n_annotators, truth, pred, results[name])
    print(f"\nSaved per-painting results to {out_path}")
    baseline_path = out_dir / f"{name}_training_mean_per_painting.csv"
    save_per_painting(baseline_path, names, n_annotators, truth, average_pred, results[average_name])
    print(f"Saved training-mean baseline results to {baseline_path}")

    return {k: v.mean() for k, v in results[name].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="?", help="CSV or training NPZ prediction file")
    parser.add_argument("--name", default="Model")
    parser.add_argument("--split", choices=["train", "test", "validation"])
    args = parser.parse_args()
    evaluate(args.predictions, args.name, args.split)
