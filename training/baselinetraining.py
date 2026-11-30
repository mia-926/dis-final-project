import csv

from model.baselines.MultiLabelModel import MultiLabelModel
from model.baselines.SingleLabelModel import SingleLabelModel
from model.baselines.TransferMultiLabelModel import TransferMultiLabelModel
from utils import generateClassLabels
from utils import trainModel
from data_processing.wikiart_processing import process_data

BATCHSIZE = 256
EPOCHS = 20
NFOLD = 1

train, test, uniquePieces = process_data()

pieceIDs = [artwork.painting for artwork in train]
emotions = [artwork.emotion for artwork in train]
image_ids = {artwork.painting_name: artwork.painting for artwork in train}

path = "data/artemis_v2/Contrastive.csv"
with open(path, newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        target = image_ids.get(row["painting"])
        if target is not None:
            pieceIDs.append(target)
            emotions.append(row["emotion"])


allLabels, multiClassData, multiClassLabels, singleClassData, singleClassLabels = generateClassLabels(pieceIDs, emotions)


num_classes = len(allLabels)

# for lr in [.01, .001, .0001, .00005]:
#     transferClassBaselineScores = trainModel(TransferMultiLabelModel, f"TransferClassBaseline_v0_v2_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr)

# for lr in [.01, .001, .0001, .00005]:
#     multiClassBaselineScores = trainModel(MultiLabelModel, f"MultiClassBaseline_v0_v2_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr)


# for lr in [.01, .001, .0001, .00005]:
#     singleClassBaselineScores = trainModel(SingleLabelModel, f"SingleClassBaseline_v0_v2_{lr}", uniquePieces, singleClassData, singleClassLabels, BATCHSIZE, EPOCHS, num_classes,"sparse_categorical_crossentropy","sparse_categorical_accuracy", NFOLD, lr)

lr = .001
multiClassBaselineScores = trainModel(MultiLabelModel, f"MultiClassBaseline_v0_v2_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr)
singleClassBaselineScores = trainModel(SingleLabelModel, f"SingleClassBaseline_v0_v2_{lr}", uniquePieces, singleClassData, singleClassLabels, BATCHSIZE, EPOCHS, num_classes,"sparse_categorical_crossentropy","sparse_categorical_accuracy", NFOLD, lr)