from pathlib import Path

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

if __name__ == "__main__":
    train, _, uniquePieces = process_data()

    pieceIDs = [artwork.painting for artwork in train]
    emotions = [artwork.emotion for artwork in train]
    allLabels, multiClassData, multiClassLabels, singleClassData, singleClassLabels =  generateClassLabels(pieceIDs, emotions)
    num_classes = len(allLabels)

    # train best version of each baseline (chosen from the earlier learning-rate sweep
    # over [.01, .001, .0001, .00005] and the transfer/fine-tuning comparisons
    lr = .001

    # Single-label CNN: best lr = 0.001
    singleClassBaselineScores = trainModel(
        SingleLabelModel, 
        f"SingleClassBaseline_v0_v2_{lr}", 
        uniquePieces, 
        singleClassData, 
        singleClassLabels, 
        BATCHSIZE, 
        EPOCHS, 
        num_classes,
        "sparse_categorical_crossentropy",
        "sparse_categorical_accuracy", 
        lr
    )

    # Multi-label CNN: best lr = 0.001
    multiClassBaselineScores = trainModel(
        MultiLabelModel, 
        f"MultiClassBaseline_v0_v2_{lr}", 
        uniquePieces, 
        multiClassData, 
        multiClassLabels, 
        BATCHSIZE, 
        EPOCHS, 
        num_classes,
        "categorical_crossentropy",
        "categorical_accuracy", 
        lr
    )

    # Transfer (frozen ResNet50): best lr = 0.001; ResNet50 beat ResNet101 
    transferName = f"TransferClassBaseline_v0_v2_{lr}"
    transferClassBaselineScores = trainModel(
        TransferMultiLabelModel, 
        transferName, 
        uniquePieces, 
        multiClassData, 
        multiClassLabels, 
        BATCHSIZE, EPOCHS, 
        num_classes,
        "categorical_crossentropy",
        "categorical_accuracy", 
        lr
    )

    # Fine-tuned transfer: best = unfreeze conv4 + conv5 at lr 1e-5,
    # starting from the transfer model trained just above
    finetune_lr = 1e-5
    finetunedMultilabelScores = trainModel(
        load_pretrained_model,
        f"{FINETUNED_NAME}_conv4_conv5_{finetune_lr}",
        uniquePieces,
        multiClassData,
        multiClassLabels,
        32,
        EPOCHS,
        num_classes,
        "categorical_crossentropy",
        "categorical_accuracy",
        finetune_lr,
        modelArgs={
            "image_shape": uniquePieces.shape[1:],
            "unfreeze_from": 4,
            "checkpoint": Path("model/savedModels") / transferName / "fold1.keras",
        },
    )
