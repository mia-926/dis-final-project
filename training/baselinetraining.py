from data_processing.data_processing import parse_artwork_data
from model.baselines.MultiLabelModel import MultiLabelModel
from model.baselines.SingleLabelModel import SingleLabelModel
from model.baselines.TransferMultiLabelModel import TransferMultiLabelModel
from utils import generateClassLabels
from utils import trainModel
from data_processing.data_processing import process_data

import numpy as np

BATCHSIZE = 256
EPOCHS = 20
NFOLD = 1

#trainingData, testingData = parse_artwork_data()
#trainingData = parse_artwork_data()

train, test, uniquePieces = process_data()

pieceIDs = np.array([artwork.painting for artwork in train])
emotions = np.array([artwork.emotion for artwork in train])

allLabels, multiClassData, multiClassLabels, singleClassData, singleClassLabels = generateClassLabels(pieceIDs, emotions)


num_classes = len(allLabels)


#singleClassBaselineScores = trainModel(SingleLabelModel, "SingleClassBaseline", uniquePieces, singleClassData, singleClassLabels, BATCHSIZE, EPOCHS, num_classes,"sparse_categorical_crossentropy","sparse_categorical_accuracy", NFOLD)

#multiClassBaselineScores = trainModel(MultiLabelModel, "MultiClassBaseline", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD)

for lr in [.01, .001, .0001, .00005]:
    transferClassBaselineScores = trainModel(TransferMultiLabelModel,  f"TransferClassBaseline_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr)

for lr in [.01, .001, .0001, .00005]:
    multiClassBaselineScores = trainModel(MultiLabelModel, f"MultiClassBaseline_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr)


for lr in [.01, .001, .0001, .00005]:
    singleClassBaselineScores = trainModel(SingleLabelModel, f"SingleClassBaseline_{lr}", uniquePieces, singleClassData, singleClassLabels, BATCHSIZE, EPOCHS, num_classes,"sparse_categorical_crossentropy","sparse_categorical_accuracy", NFOLD, lr)
