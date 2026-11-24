"""
Builds the ground-truth emotion distribution file used for evaluation.

For every painting in the ArtEmis annotations, this counts how many annotators chose each of the
9 emotions and divides by the total number of annotators, giving a vector that sums to 1.
Example: 5/5 annotators chose sadness -> sadness = 1.0, every other emotion = 0.0.

Output (CSV, one row per painting):
    painting, split, n_annotators, amusement, awe, contentment, excitement, anger, disgust, fear, sadness, something_else

- Rows are keyed by painting name, so model predictions should be matched by name, not row order.
- `split` is "train" or "test", using the same hash split as data_processing.py, so you can
  evaluate on test paintings only.
- To rank paintings by an emotion, sort by that column.

This script only needs the annotation CSV (no images, no TensorFlow). Run from the repo root:
    python3 -m data_processing.build_emotion_distributions
"""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

directory = Path(__file__).parent.parent
text_path = directory / "data" / "artemis_v0" / "artemis_dataset_release_v0.csv"
output_path = directory / "data" / "artemis_v0" / "emotion_distributions.csv"

# Fixed emotion order. Every file and model output must use this column order.
EMOTIONS = [
    "amusement", "awe", "contentment", "excitement",  # positive
    "anger", "disgust", "fear", "sadness",            # negative
    "something else",
]
EMOTION_TO_INDEX = {emotion: i for i, emotion in enumerate(EMOTIONS)}
# CSV-friendly column names ("something else" -> "something_else")
EMOTION_COLUMNS = [emotion.replace(" ", "_") for emotion in EMOTIONS]

# Must match `salt` and `split` in data_processing.py so the train/test split is identical.
# They are duplicated here so this script does not import keras.
SALT = "a"
SPLIT = 0.8


def get_split(painting):
    """Returns "train" or "test" using the same hash as data_processing.parse_artwork_data()."""
    hash = hashlib.md5((painting + SALT).encode("utf-8")).hexdigest()
    normalized_hash = int(hash, 16) / (1 << 128)
    return "test" if normalized_hash > SPLIT else "train"


def count_emotions(path=text_path):
    """Returns {painting: array of 9 vote counts} from the ArtEmis annotation CSV."""
    counts = defaultdict(lambda: np.zeros(len(EMOTIONS), dtype=np.int64))
    with open(path, "r", newline="", encoding="utf-8") as artemis_dataset:
        reader = csv.DictReader(artemis_dataset)
        for line_number, row in enumerate(reader, start=2):
            emotion = row["emotion"]
            if emotion not in EMOTION_TO_INDEX:
                raise ValueError(f"Line {line_number}: unknown emotion '{emotion}'")
            counts[row["painting"]][EMOTION_TO_INDEX[emotion]] += 1
    return counts


def build_emotion_distributions(path=text_path, out_path=output_path):
    counts = count_emotions(path)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["painting", "split", "n_annotators"] + EMOTION_COLUMNS)
        for painting in sorted(counts):
            votes = counts[painting]
            total = votes.sum()
            distribution = votes / total
            writer.writerow(
                [painting, get_split(painting), int(total)]
                + [f"{p:.6f}" for p in distribution]
            )

    n_test = sum(get_split(p) == "test" for p in counts)
    print(f"Wrote {len(counts)} paintings ({len(counts) - n_test} train, {n_test} test) to {out_path}")


def load_emotion_distributions(path=output_path, split=None):
    """
    Loads the distribution file. Returns (painting_names, distributions, n_annotators), where
    distributions has shape (num_paintings, 9) in EMOTIONS order.
    Pass split="train" or split="test" to keep only one split.
    """
    names, distributions, n_annotators = [], [], []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if split is not None and row["split"] != split:
                continue
            names.append(row["painting"])
            n_annotators.append(int(row["n_annotators"]))
            distributions.append([float(row[column]) for column in EMOTION_COLUMNS])
    return np.array(names), np.array(distributions, dtype=np.float32), np.array(n_annotators)


if __name__ == "__main__":
    build_emotion_distributions()
