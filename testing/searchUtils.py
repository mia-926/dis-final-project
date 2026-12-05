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

from data_processing.download_smk import DIRECTORY
from backend.thumbnails import thumbnailPath

#Section for Artemis Test Image Utils

def generateSearchData(testData, uniquePieces, multiClassPath, imageEncoderPath, allLabels,outputPath="data/search", batchSize=32, imageBaseUrl="/images"):
    """This functions Loads the Artemis Test data and combines it with its meta data
        It then passes this to the exportSearchData function for procressing"""
    artworks = {artwork.painting_name: artwork for artwork in testData}
    artworks = [artworks[name] for name in sorted(artworks)]
    pieceIDs = np.array([artwork.painting for artwork in artworks])
    paintings = []
    for artwork in artworks: #Have to add the metaData to each of the artwork pieces (TestData removes it)
        details = parse_wikiart_json(artwork.painting_name)
        imageFile = Path(artwork.painting_path).relative_to(image_path).as_posix()
        paintings.append({
            "id": artwork.painting_name,
            "title": details["title"],
            "artist": details["artist"],
            "imageUrl": imageBaseUrl.rstrip("/") + "/" + quote(imageFile)
        })
    return exportSearchData(paintings, uniquePieces, pieceIDs, multiClassPath, imageEncoderPath, allLabels, outputPath, batchSize)

#------------------------------------------------------
#Section for SMK Image Utils

class ImageFiles:
    #This class makes working this the SMK image files saved from DownloadSMK() consistent and easy
    def __init__(self, paintings):
        self.paths = [DIRECTORY / "images" / painting["filename"] for painting in paintings]

    def __getitem__(self, indices):
        #this function returns the image in a format ready for the forward pass
        return np.array([
            np.asarray(keras.utils.load_img(self.paths[i], target_size=(224, 224)), dtype=np.uint8)
            for i in indices
        ])


def generateSMKSearchData(paintings, multiClassPath, imageEncoderPath, allLabels, outputPath="data/search/smk", batchSize=32):
    """This functions Loads the SMK data and then passes this to the exportSearchData function for procressing
        It also creates the thumbnails for all of the images to speed up search"""
    images = ImageFiles(paintings)
    paintings = exportSearchData(paintings, images, np.arange(len(paintings)), multiClassPath, imageEncoderPath, allLabels, outputPath, batchSize)
    for path in images.paths:
        thumbnailPath(path, "smk")
    return paintings

#------------------------------------------------------
#Section for Shared Image Utils

def predictImages(model, uniquePieces, pieceIDs, batchSize):
    """This function runs a forward pass on an image for a given model
        It works for both the latentSpace Image encoder and the MultiClass CNN"""
    predictions = []
    for start in range(0, len(pieceIDs), batchSize): #does predictions in batches
        images = uniquePieces[pieceIDs[start:start + batchSize]]
        predictions.append(np.asarray(model(images, training=False)))
    return np.concatenate(predictions)

def exportSearchData(paintings, uniquePieces, pieceIDs, multiClassPath, imageEncoderPath, allLabels, outputPath, batchSize=32):
    """This function runs the forward pass of the MultiClass CNN and the LatentSpace model through all the paintings provided
       It then saves these results to be used by the search engine as 2 outputs
       1.)painting.json: a json array containing the painting info and Emotion Score from the CNN
       2.)imageVectors.npz: an np file that contains all the corresponding image vectors from the latent space model"""
    custom_objects={"MultiLabelModel": MultiLabelModel,"TransferMultiLabelModel":TransferMultiLabelModel, "FineTunedTransferMultiLabelModel": FineTunedTransferMultiLabelModel}
    multiClassModel = keras.models.load_model(multiClassPath,custom_objects=custom_objects,compile=False)
    custom_objects={"latentSpaceModel": latentSpaceModel, "ImageEncoder": ImageEncoder, "projectionRelu": projectionRelu}
    latentModel = keras.models.load_model(imageEncoderPath,custom_objects=custom_objects,compile=False,safe_mode=False)
    emotionScores = predictImages(multiClassModel, uniquePieces, pieceIDs, batchSize)
    imageVectors = predictImages(latentModel.imageEncoder, uniquePieces, pieceIDs, batchSize)

    for painting, scores in zip(paintings, emotionScores):
        painting["emotionScores"] = {label: float(score) for label, score in zip(allLabels, scores)}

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
    return paintings
