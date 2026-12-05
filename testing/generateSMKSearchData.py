import json

from data_processing.download_smk import downloadSMK
from testing.searchUtils import generateSMKSearchData

MULTICLASSMODEL = "model/savedModels/bestModels/TransferModel.keras"
IMAGEENCODER = "model/savedModels/bestModels/LatentModel.keras"

#This function generates the search data for the SMK art

if __name__ == "__main__":
    paintings = downloadSMK()
    with open("data/search/paintings.json", encoding="utf-8") as file:
        allLabels = list(json.load(file)[0]["emotionScores"])
    generateSMKSearchData(paintings, MULTICLASSMODEL, IMAGEENCODER, allLabels)
