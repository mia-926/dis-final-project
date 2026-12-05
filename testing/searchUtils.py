import json
from pathlib import Path
from urllib.parse import quote

import keras
import numpy as np

from data_processing.wikiart_processing import parse_wikiart_json, image_path
from model.baselines.MultiLabelModel import MultiLabelModel
from model.baselines.TransferMultiLabelModel import TransferMultiLabelModel
from model.baselines.FineTunedTransferMultiLabelModel import FineTunedTransferMultiLabelModel
from model.latentSpaceModel.latentSpaceModel import ImageEncoder, projectionRelu
from model.latentSpaceModel.latentSpaceModel import latentSpaceModel

def predictImages(model, uniquePieces, pieceIDs, batchSize):
    predictions = []
    for start in range(0, len(pieceIDs), batchSize):
        images = uniquePieces[pieceIDs[start:start + batchSize]]
        predictions.append(np.asarray(model(images, training=False)))
    return np.concatenate(predictions)


def generateSearchData(testData, uniquePieces, multiClassPath, imageEncoderPath, allLabels,outputPath="data/search", batchSize=32, imageBaseUrl="/images"):
    artworks = {artwork.painting_name: artwork for artwork in testData}
    artworks = [artworks[name] for name in sorted(artworks)]
    pieceIDs = np.array([artwork.painting for artwork in artworks])
    custom_objects={"MultiLabelModel": MultiLabelModel,"TransferMultiLabelModel":TransferMultiLabelModel, "FineTunedTransferMultiLabelModel": FineTunedTransferMultiLabelModel}
    
    multiClassModel = keras.models.load_model(multiClassPath,custom_objects=custom_objects,compile=False)

    custom_objects={"latentSpaceModel": latentSpaceModel, "ImageEncoder": ImageEncoder, "projectionRelu": projectionRelu}

    latentModel = keras.models.load_model(imageEncoderPath,custom_objects=custom_objects,compile=False,safe_mode=False)
    emotionScores = predictImages(multiClassModel, uniquePieces, pieceIDs, batchSize)
    imageVectors = predictImages(latentModel.imageEncoder, uniquePieces, pieceIDs, batchSize)

    paintings = []
    for artwork, scores in zip(artworks, emotionScores):
        details = parse_wikiart_json(artwork.painting_name)
        imageFile = Path(artwork.painting_path).relative_to(image_path).as_posix()
        paintings.append({
            "id": artwork.painting_name,
            "title": details["title"],
            "artist": details["artist"],
            "imageUrl": imageBaseUrl.rstrip("/") + "/" + quote(imageFile),
            "emotionScores": {label: float(score) for label, score in zip(allLabels, scores)}
        })

    outputPath = Path(outputPath)
    outputPath.mkdir(parents=True, exist_ok=True)
    with open(outputPath / "paintings.json", "w", encoding="utf-8") as file:
        json.dump(paintings, file, indent=4, ensure_ascii=False, allow_nan=False)

    np.savez_compressed(
        outputPath / "imageVectors.npz",
        ids=np.array([painting["id"] for painting in paintings]),
        imageVectors=imageVectors,
        imageEncoderPath=str(Path(imageEncoderPath).resolve())
    )
    print(f"Saved {len(paintings)} paintings and their vectors to {outputPath}")
    return paintings

