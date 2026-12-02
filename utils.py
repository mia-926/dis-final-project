import numpy as np
from sklearn.model_selection import KFold, train_test_split
from tensorflow import keras, constant
import matplotlib.pyplot as plt
import os 
import pickle

def generateClassLabels(pieceIDs, emotions):
    uniquePieceIDs, pieceIndex = np.unique(pieceIDs, return_inverse=True)

    emotions = np.char.lower(np.char.strip(np.asarray(emotions, dtype=str)))
    uniqueEmotions, emotionsID = np.unique(emotions, return_inverse=True)

    counts = np.zeros((len(uniquePieceIDs), len(uniqueEmotions)))
    np.add.at(counts, (pieceIndex, emotionsID), 1)

    multiClassLabels = counts / counts.sum(axis=1, keepdims=True)

    singleClassPieces = np.where((counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1)[0]
    singleClassLabels = np.argmax(counts[singleClassPieces], axis=1)

    return (
        uniqueEmotions,
        uniquePieceIDs,
        multiClassLabels,
        uniquePieceIDs[singleClassPieces],
        singleClassLabels
    )

def initializeModel(ModelClass, num_classes, loss, metric, lr, *, modelArgs=None):
    """Construct and compile a model with optional constructor arguments."""
    model = ModelClass(num_classes, **(modelArgs or {}))


    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=[metric]
    )
    return model


def plotHistory(histories, name, metric):
    metrics = [metric] if isinstance(metric, str) else metric

    for key in ["loss"] + metrics:
        plt.figure()

        for history in histories:
            plt.plot(history[key], color="blue", label="Training")
            plt.plot(history["val_" + key], color="orange", label="Validation")

        plt.title(f"{name} {key}")
        plt.xlabel("Epoch")
        plt.ylabel(key)
        plt.legend()
        plt.savefig(f"results/{name}{key}.png")
        plt.close()

class ImageBatches(keras.utils.Sequence):
    def __init__(self, allPieces, X, y, indices, batch_size, shuffle=False):
        super().__init__()
        self.allPieces = allPieces
        self.X = X
        self.y = y
        self.indices = indices.copy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, batchNum):
        batchID = self.indices[batchNum * self.batch_size:(batchNum + 1) * self.batch_size]
        return self.allPieces[self.X[batchID]], self.y[batchID]

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


def trainModel(ModelClass, name, allPieces, X, y, batch_size, epochs, num_classes, loss, metric, nFolds, lr, *, modelArgs=None, training_seed=None, prepare_fold=None):
    os.makedirs(f"model/savedModels/{name}", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    #kfold = KFold(n_splits=nFolds, shuffle=True, random_state=2026)

    if nFolds == 1:
        trainID, valID = train_test_split(np.arange(len(X)), test_size=0.2, random_state=2026)
        splits = [(trainID, valID)]
    else:
        splits = KFold(n_splits=nFolds, shuffle=True, random_state=2026).split(X)

    histories = []
    scores = []
    predictions = np.full((len(X), num_classes), np.nan) 
    
    for foldNum, (trainID, valID) in enumerate(splits):
        keras.backend.clear_session()
        if training_seed is not None:
            keras.utils.set_random_seed(training_seed)

        model = initializeModel(ModelClass, num_classes, loss, metric, lr, modelArgs=modelArgs)
        trainData = ImageBatches(allPieces, X, y, trainID, batch_size, shuffle=True)
        valData = ImageBatches(allPieces, X, y, valID, batch_size)
        if prepare_fold is not None:
            prepare_fold(model, trainData, valData)

        history = model.fit(
            trainData,
            validation_data=valData,
            shuffle=False,
            epochs=epochs,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=3,
                    restore_best_weights=True,
                    verbose=1
                )
            ]
        )
        result = model.evaluate(
            valData,
            verbose=0, return_dict=True
        )

        predictions[valID] = model.predict(valData, verbose=0)

        histories.append(history.history)
        scores.append([result["loss"], result[metric]])
        model.save(f"model/savedModels/{name}/fold{foldNum + 1}.keras")

        with open(f"results/{name}_history.pkl", "wb") as f:
            pickle.dump(histories, f)

        np.save(f"results/{name}_scores.npy", np.array(scores))
        np.save(f"results/{name}_predictions.npy", predictions)

    np.savez(f"results/{name}_predictions.npz", pieces=X, predictions=predictions)
    scores = np.array(scores)

    print(f"{name} validation results:")
    print(f"Loss: {scores[:, 0].mean()} +/- {scores[:, 0].std()}")
    print(f"Accuracy: {scores[:, 1].mean()} +/- {scores[:, 1].std()}")

    plotHistory(histories, name, metric)
    return scores


def ensemblePredict(X, name, ModelClass, n_folds=5):
    predictions = []

    for fold in range(n_folds):
        model = keras.models.load_model(
            f"model/savedModels/{name}/fold{fold + 1}.keras",
            custom_objects={ModelClass.__name__: ModelClass},
            compile=False
        )
        predictions.append(model.predict(X, verbose=0))

    return np.mean(predictions, axis=0)


def testPlot(name, allLabels, trueLabels, predictions):
    plt.figure()
    plt.legend()
    plt.title(f"{name}")
    plt.xlabel("Epoch")
    plt.ylabel(key)
    plt.savefig(f"results/{name}{key}.png")
    #plt.show()


def initializeLatentModel(ModelClass, allLabels, emotionLossWeight, latentSpaceDimension, temperature, lr):
    """Construct and compile a Latent model with optional constructor arguments."""
    model = ModelClass(allLabels, latentSpaceDimension, temperature, emotionLossWeight)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
    )
    return model

def generateLatentClassLabels(pieceIDs, emotions, explanations):    
    uniquePieceIDs, pieceIndex = np.unique(pieceIDs, return_inverse=True)

    emotions = np.char.replace(np.char.lower(np.char.strip(np.asarray(emotions, dtype=str))), "_", " ")

    uniqueEmotions = np.array([
        "amusement", "anger", "awe", "contentment", "disgust", "excitement",
        "fear", "sadness", "something else"
    ])
    emotionIndex = {emotion: i for i, emotion in enumerate(uniqueEmotions)}
    emotionsID = [emotionIndex[emotion] for emotion in emotions]

    counts = np.zeros((len(uniquePieceIDs), len(uniqueEmotions)), dtype=np.float32)
    np.add.at(counts, (pieceIndex, emotionsID), 1)

    multiClassLabels = counts / counts.sum(axis=1, keepdims=True)

    groupedExplanations = [[] for _ in uniquePieceIDs]

    for i, explanation in zip(pieceIndex, explanations):
        if explanation is not None and str(explanation).strip():
            groupedExplanations[i].append(explanation)


    return uniqueEmotions, uniquePieceIDs, multiClassLabels, groupedExplanations

class LatentImageBatches(keras.utils.Sequence):
    def __init__(self, allPieces, X, emotions, explanations, indices, batch_size, shuffle=False):
        super().__init__()
        self.allPieces = allPieces
        self.X = X
        self.emotions = emotions
        self.explanations = explanations
        self.indices = indices.copy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, batchNum):
        batchID = self.indices[
            batchNum * self.batch_size:
            (batchNum + 1) * self.batch_size
        ]

        images = self.allPieces[self.X[batchID]]

        descriptions = constant([
            np.random.choice(self.explanations[i])
            if self.shuffle else self.explanations[i][0]
            for i in batchID
        ])

        emotion_distributions = self.emotions[batchID]
        return (images, descriptions), emotion_distributions

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


def trainLatentModel(ModelClass, name, allPieces, X, emotions, explanations, batch_size, epochs, allLabels, latentSpaceDimension, temperatures, emotionLossWeight, lr):
    os.makedirs(f"model/savedModels/{name}", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    trainID, valID = train_test_split(np.arange(len(X)), test_size=0.1, random_state=2026)

    histories = []
    scores = []
    predictions = np.full((len(X), latentSpaceDimension), np.nan)

    
    keras.backend.clear_session()

    model = initializeLatentModel(ModelClass, allLabels, emotionLossWeight, latentSpaceDimension, temperatures, lr)
    trainData = LatentImageBatches(allPieces, X, emotions, explanations, trainID, batch_size, shuffle=True)
    valData = LatentImageBatches(allPieces, X, emotions, explanations, valID, batch_size)


    history = model.fit(
        trainData,
        validation_data=valData,
        shuffle=False,
        epochs=epochs,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1
            )
        ]
    )
    result = model.evaluate(
        valData,
        verbose=0, return_dict=True
    )

    imageVectors, textVectors = model.predict(valData, verbose=0)
    predictions[valID] = imageVectors

    histories.append(history.history)
    scores.append([
        result["loss"],
        result["contrastive_loss"],
        result["emotion_loss"]
    ])

    model.save(f"model/savedModels/{name}/model.keras")
    model.imageEncoder.save(f"model/savedModels/{name}/image_encoder.keras")
    model.textEncoder.save(f"model/savedModels/{name}/text_encoder.keras")

    with open(f"results/{name}_history.pkl", "wb") as f:
        pickle.dump(histories, f)

    scores = np.array(scores)
    np.save(f"results/{name}_scores.npy", scores)
    np.save(f"results/{name}_predictions.npy", predictions)

    np.savez(
        f"results/{name}_predictions.npz",
        pieces=X,
        predictions=predictions
    )

    print(f"{name} validation results:")
    print(f"Loss: {scores[0, 0]:.4f}")
    print(f"Contrastive Loss: {scores[0, 1]:.4f}")
    print(f"Emotion Loss: {scores[0, 2]:.4f}")

    plotHistory(histories, name, ["contrastive_loss", "emotion_loss"])

    return scores

