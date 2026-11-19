from data_processing.data_processing import parse_artwork_data
from model.baselines.MultiLabelModel import MultiLabelModel
from model.baselines.SingleLabelModel import SingleLabelModel
from training.utils import generateClassLabels
from training.utils import trainModel

import numpy as np

BATCHSIZE = 256
EPOCHS = 20
NFOLD = 5

#trainingData, testingData = parse_artwork_data()
trainingData = parse_artwork_data()

pieces = np.array([artwork.painting_path for artwork in trainingData])
emotions = np.array([artwork.emotion for artwork in trainingData])

allLabels, multiClassData, multiClassLabels, singleClassData, singleClassLabels = generateClassLabels(pieces, emotions)


num_classes = len(allLabels)

singleClassBaselineScores = trainModel(SingleLabelModel, "SingleClassBaseline", singleClassData, singleClassLabels, BATCHSIZE, EPOCHS, num_classes,"sparse_categorical_crossentropy","sparse_categorical_accuracy", NFOLD)

multiClassBaselineScores = trainModel(multiClassData, "MultiClassBaseline", multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD)