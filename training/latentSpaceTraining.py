import csv

from model.latentSpaceModel.latentSpaceModel import latentSpaceModel
from utils import generateLatentClassLabels
from utils import trainLatentModel
from data_processing.wikiart_processing import process_data
from sklearn.model_selection import train_test_split
import numpy as np

BATCHSIZE = 32
EPOCHS = 20
LATENTSPACEDIMENSION = 256
trainVal, test, uniquePieces = process_data()


pieceIDs = [artwork.painting for artwork in trainVal]
explanations = [artwork.explanation for artwork in trainVal]
emotions = [artwork.emotion for artwork in trainVal]
image_ids = {artwork.painting_name: artwork.painting for artwork in trainVal}

path = "data/artemis_v2/Contrastive.csv"
with open(path, newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        target = image_ids.get(row["painting"])
        if target is not None:
            pieceIDs.append(target)
            emotions.append(row["emotion"])
            explanations.append(row["utterance"])


allLabels, testValData, testValEmotions, testValExplanations = generateLatentClassLabels(pieceIDs, emotions, explanations)

for temperatures in [{"contrastive": 0.07, "emotion": 0.1}, {"contrastive": 0.1, "emotion": 0.2}]:
     for lr in [.0001, .001]:
         for emotionLossWeight in [.1, .25]:
             latentSpaceModelScores = trainLatentModel(latentSpaceModel, f"latentSpaceModelv0_c{temperatures['contrastive']}_e{temperatures['emotion']}_lr{lr}_w{emotionLossWeight}", uniquePieces, testValData, testValEmotions, testValExplanations, BATCHSIZE, EPOCHS, allLabels, LATENTSPACEDIMENSION, temperatures, emotionLossWeight, lr)

