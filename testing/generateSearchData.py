import numpy as np

from data_processing.wikiart_processing import process_data
from testing.searchUtils import generateSearchData


if __name__ == "__main__":
    MULTICLASSMODEL = "model/savedModels/bestModels/TransferModel.keras"
    IMAGEENCODER = "model/savedModels/bestModels/LatentModel.keras"

    train, test, uniquePieces = process_data()
    allLabels = np.unique([artwork.emotion.strip().lower() for artwork in train])
    generateSearchData(test, uniquePieces, MULTICLASSMODEL, IMAGEENCODER, allLabels)
