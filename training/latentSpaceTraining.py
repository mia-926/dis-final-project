import keras

from model.latentSpaceModel.latentSpaceModel import latentSpaceModel
from utils import generateLatentClassLabels
from utils import trainLatentModel
from data_processing.wikiart_processing import process_data

BATCHSIZE = 32
EPOCHS = 30
FINETUNE_EPOCHS = 8
LATENTSPACEDIMENSION = 256

#This file trains the best LatentSpaceModel
trainVal, test, uniquePieces = process_data()

pieceIDs = [artwork.painting for artwork in trainVal]
explanations = [artwork.explanation for artwork in trainVal]
emotions = [artwork.emotion for artwork in trainVal]
image_ids = {artwork.painting_name: artwork.painting for artwork in trainVal}

allLabels, testValData, testValEmotions, testValExplanations = generateLatentClassLabels(pieceIDs, emotions, explanations)

# Stage 1: train with ResNet50 + MiniLM frozen, using the best settings from the sweeps
temperatures = {"contrastive": 0.07, "emotion": 0.1}
lr = .0005
emotionLossWeight = .4
name = f"latentSpaceModelv1_c{temperatures['contrastive']:g}_e{temperatures['emotion']:g}_lr{lr:g}_w{emotionLossWeight:g}"
latentSpaceModelScores = trainLatentModel(latentSpaceModel, name, uniquePieces, testValData, testValEmotions, testValExplanations, BATCHSIZE, EPOCHS, allLabels, LATENTSPACEDIMENSION, temperatures, emotionLossWeight, lr)

# Stage 2: fine-tune the stage 1 model, unfreezing ResNet50's conv5 stage and MiniLM's last transformer block
def loadFineTuneModel(*args):
    model = keras.models.load_model(f"model/savedModels/{name}/model.keras", compile=False, safe_mode=False)
    model.imageEncoder.base_model.trainable = True
    for layer in model.imageEncoder.base_model.layers:
        layer.trainable = layer.name.startswith("conv5_") and not isinstance(layer, keras.layers.BatchNormalization)
    model.textEncoder.base_model.trainable = True
    lastBlock = model.textEncoder.base_model.backbone.transformer_layers[-1]
    for layer in model.textEncoder.base_model.backbone.layers:
        layer.trainable = layer is lastBlock
    return model

finetune_lr = 1e-5
finetunedScores = trainLatentModel(loadFineTuneModel, "resnet50_minilm_finetuned", uniquePieces, testValData, testValEmotions, testValExplanations, BATCHSIZE, FINETUNE_EPOCHS, allLabels, LATENTSPACEDIMENSION, temperatures, emotionLossWeight, finetune_lr)
