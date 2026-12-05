import csv
import matplotlib.pyplot as plt
import numpy as np
from data_processing.wikiart_processing import process_data


# NOTE: run from terminal with the command: python -m results.data_generation

SPLIT = 0.8
CONTRASTIVE_PATH = "data/artemis_v2/Contrastive.csv"

train, test, _ = process_data()
emotions = {}  # emotion -> [train annotations, test annotations, total]


def add_emotion(emotion, split):
    """Add one annotation to the requested split and to the total."""
    if emotion not in emotions:
        emotions[emotion] = [0, 0, 0]

    split_index = 0 if split == "train" else 1
    emotions[emotion][split_index] += 1
    emotions[emotion][2] += 1


# Counts original ArtEmis annotations: 
for artwork in train:
    add_emotion(artwork.emotion, "train")

for artwork in test:
    add_emotion(artwork.emotion, "test")


# Matches each contrastive annotation to the split containing its painting: 
train_painting_names = {artwork.painting_name for artwork in train}
test_painting_names = {artwork.painting_name for artwork in test}

overlap = train_painting_names & test_painting_names
if overlap:
    raise ValueError(
        f"{len(overlap)} paintings appear in both train and test splits." # this should never happen but it's here just in case 
    )

matched_train = 0
matched_test = 0
unmatched = 0

with open(CONTRASTIVE_PATH, newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        painting = row["painting"]

        if painting in train_painting_names:
            add_emotion(row["emotion"], "train")
            matched_train += 1
        elif painting in test_painting_names:
            add_emotion(row["emotion"], "test")
            matched_test += 1
        else:
            unmatched += 1

print(f"Contrastive annotations added to train: {matched_train}")
print(f"Contrastive annotations added to test: {matched_test}")
print(f"Unmatched contrastive annotations skipped: {unmatched}")


emotion_names = list(emotions.keys())
x = np.arange(len(emotion_names))
width = 0.2

train_count = [emotions[name][0] for name in emotion_names]
test_count = [emotions[name][1] for name in emotion_names]
total_count = [emotions[name][2] for name in emotion_names]


# Raw annotation counts: 
fig, ax = plt.subplots()
ax.bar(x - width, train_count, width=width, label="Train")
ax.bar(x, test_count, width=width, label="Test")
ax.bar(x + width, total_count, width=width, label="Total")

ax.set_xticks(x)
ax.set_xticklabels(emotion_names, rotation=30, ha="right")
ax.set_ylabel("Annotation count")
ax.set_title("Emotion Annotation Distribution in Train and Test Sets")
ax.legend()
fig.tight_layout()
plt.show()


# Counts adjusted for the train/test split: 
if not 0 < SPLIT < 1:
    raise ValueError("SPLIT must be between 0 and 1.")

train_adjusted = [count / SPLIT for count in train_count]
test_adjusted = [count / (1 - SPLIT) for count in test_count]

fig, ax = plt.subplots()
ax.bar(x - width / 2, train_adjusted, width=width, label="Train adjusted")
ax.bar(x + width / 2, test_adjusted, width=width, label="Test adjusted")

ax.set_xticks(x)
ax.set_xticklabels(emotion_names, rotation=30, ha="right")
ax.set_ylabel("Estimated annotation count")
ax.set_title("Emotion Annotations Adjusted for the Train/Test Split")
ax.legend()
fig.tight_layout()
plt.show()
