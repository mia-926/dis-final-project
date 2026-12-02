import csv

from model.baselines.MultiLabelModel import MultiLabelModel
from model.baselines.SingleLabelModel import SingleLabelModel
from model.baselines.TransferMultiLabelModel import TransferMultiLabelModel
from model.baselines.FineTunedTransferMultiLabelModel import (
    NAME as FINETUNED_NAME,
    load_pretrained_model,
)
from utils import generateClassLabels
from utils import trainModel
from data_processing.wikiart_processing import process_data

BATCHSIZE = 256
EPOCHS = 20
NFOLD = 1


def load_baseline_data():
    train, _, uniquePieces = process_data()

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
    return uniquePieces, generateClassLabels(pieceIDs, emotions)


if __name__ == "__main__":
    uniquePieces, labels = load_baseline_data()
    allLabels, multiClassData, multiClassLabels, singleClassData, singleClassLabels = labels
    num_classes = len(allLabels)

    # for lr in [.01, .001, .0001, .00005]:
    #     transferClassBaselineScores = trainModel(TransferMultiLabelModel, f"TransferClassBaseline_v0_v2_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr)

    # for lr in [.01, .001, .0001, .00005]:
    #     multiClassBaselineScores = trainModel(MultiLabelModel, f"MultiClassBaseline_v0_v2_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr)


    # for lr in [.01, .001, .0001, .00005]:
    #     singleClassBaselineScores = trainModel(SingleLabelModel, f"SingleClassBaseline_v0_v2_{lr}", uniquePieces, singleClassData, singleClassLabels, BATCHSIZE, EPOCHS, num_classes,"sparse_categorical_crossentropy","sparse_categorical_accuracy", NFOLD, lr)

    lr = .001
    # multiClassBaselineScores = trainModel(MultiLabelModel, f"MultiClassBaseline_v0_v2_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr)
    # singleClassBaselineScores = trainModel(SingleLabelModel, f"SingleClassBaseline_v0_v2_{lr}", uniquePieces, singleClassData, singleClassLabels, BATCHSIZE, EPOCHS, num_classes,"sparse_categorical_crossentropy","sparse_categorical_accuracy", NFOLD, lr)
    #transferClassBaselineScores = trainModel(TransferMultiLabelModel, f"LargeTransferClassBaseline_cnn_v0_v2_{lr}", uniquePieces, multiClassData, multiClassLabels, BATCHSIZE, EPOCHS, num_classes,"categorical_crossentropy","categorical_accuracy", NFOLD, lr, modelArgs={"size":"large"})
    finetune_lr = 1e-5
    finetunedMultilabelScores = trainModel(
        load_pretrained_model,
        f"{FINETUNED_NAME}_{finetune_lr}",
        uniquePieces,
        multiClassData,
        multiClassLabels,
        32,
        EPOCHS,
        num_classes,
        "categorical_crossentropy",
        "categorical_accuracy",
        1,
        finetune_lr,
        modelArgs={"image_shape": uniquePieces.shape[1:]},
    )
