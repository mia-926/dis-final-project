import matplotlib.pyplot as plt 
import numpy as np
from PIL import Image
from data_processing.wikiart_processing import process_data 

"""
This file plots how many artworks hvae each emotion in
the train and test sets
"""
# NOTE: run from terminal with the command: python -m results.data_generation 

SPLIT = 0.8 # 80% train, 20% test 
train, test, _ = process_data()
emotions = dict() # emotion -> [[train], [test], [total]]

for artwork in train: 
    emotion = artwork.emotion 
    if emotion not in emotions: 
        emotions[emotion] = [1, 0, 1] 
    else: 
        emotions[emotion][0] += 1 
        emotions[emotion][2] += 1

for artwork in test: 
    emotion = artwork.emotion 
    if emotion not in emotions: 
        emotions[emotion] = [0, 1, 1] 
    else: 
        emotions[emotion][1] += 1 
        emotions[emotion][2] += 1

emotion_names = list(emotions.keys())
x = np.arange(len(emotion_names))
width = 0.2

train_count = [emotions[name][0] for name in emotion_names]
test_count = [emotions[name][1] for name in emotion_names]
total_count = [emotions[name][2] for name in emotion_names]

# 1. Raw counts 
fig, ax = plt.subplots()
ax.bar(x - width, train_count, width=width, label="Train")
ax.bar(x, test_count, width=width, label="Test")
ax.bar(x + width, total_count, width=width, label="Total")

ax.set_xticks(x)
ax.set_xticklabels(emotion_names)
ax.set_ylabel("Frequency")
ax.set_title("Emotion Distribution in Train and Test Sets")
ax.legend()
plt.show()

# 2. Counts adjusted for the train/test split
if not 0 < SPLIT < 1:
    raise ValueError("SPLIT must be between 0 and 1.")

train_adjusted = [count / SPLIT for count in train_count]
test_adjusted = [count / (1 - SPLIT) for count in test_count]

fig, ax = plt.subplots()
ax.bar(x - width, train_adjusted, width=width, label="Train adjusted")
ax.bar(x, test_adjusted, width=width, label="Test adjusted")
ax.bar(x + width, total_count, width=width, label="Total")

ax.set_xticks(x)
ax.set_xticklabels(emotion_names)
ax.set_ylabel("Estimated artwork count")
ax.set_title("Emotion Counts Adjusted for the Train/Test Split")
ax.legend()
plt.show()
