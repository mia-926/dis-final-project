from data_processing.wikiart_processing import parse_artwork_data
from model.baselines.MultiLabelModel import MultiLabelModel
from model.baselines.SingleLabelModel import SingleLabelModel
from utils import ensemblePredict
from utils import generateClassLabels

import numpy as np

BATCHSIZE = 256
EPOCHS = 20
NFOLD = 5

trainingData, testingData = parse_artwork_data()

pieces = np.array([artwork.painting_path for artwork in testingData])
emotions = np.array([artwork.emotion for artwork in testingData])

allLabels, multiClassData, multiClassLabels, singleClassData, singleClassLabels = generateClassLabels(pieces, emotions)


singleLabelModelTestPredictions = ensemblePredict(testingData, "SingleClassBaseline", SingleLabelModel)
singleLabelModelTestPredictions = np.argmax(singleLabelModelTestPredictions, axis=1)


multiLabelModelTestPredictions = ensemblePredict(testingData, "MultiClassBaseline", MultiLabelModel)

