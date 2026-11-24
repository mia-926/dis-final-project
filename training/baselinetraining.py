from data_processing.data_processing import parse_artwork_data
from model.baselines.MultiLabelModel import MultiLabelModel
from model.baselines.SingleLabelModel import SingleLabelModel
from training.utils import generateClassLabels
from training.utils import trainModel
from data_processing.data_processing import process_data

import numpy as np

BATCHSIZE = 256
EPOCHS = 20
NFOLD = 5

#trainingData, testingData = parse_artwork_data()
#trainingData = parse_artwork_data()

uniquePieces, train, test = process_data()

emotions = sorted({a.emotion for a in train})
emotion_to_id = {e: i for i, e in enumerate(emotions)}

X_train = np.stack([a.painting for a in train])                      # (N, 224, 224, 3) uint8
y_train = np.array([emotion_to_id[a.emotion] for a in train], dtype=np.int32)
X_test  = np.stack([a.painting for a in test])
y_test  = np.array([emotion_to_id[a.emotion] for a in test], dtype=np.int32)


# Load images on demand, not all at once:
# art = train[0]
# img = art.process_image(art.painting_path)   # shape (1, 224, 224, 3)
# print(art.emotion, art.explanation)

pieceIDs = np.array([artwork.painting for artwork in train])
emotions = np.array([artwork.emotion for artwork in train])

allLabels, multiClassData, multiClassLabels, singleClassData, singleClassLabels = generateClassLabels(uniquePieces, pieceIDs, emotions)


num_classes = len(allLabels)

singleClassBaselineScores = trainModel(SingleLabelModel, "SingleClassBaseline", singleClassData, singleClassLabels, BATCHSIZE, EPOCHS, num_classes,"sparse_categorical_crossentropy","sparse_categorical_accuracy", NFOLD)

multiClassBaselineScores = trainModel(MultiLabelModel, "MultiClassBaseline", multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD)