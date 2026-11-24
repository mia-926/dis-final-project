import numpy as np
from sklearn.model_selection import KFold, train_test_split
from tensorflow import keras
import matplotlib.pyplot as plt
import os 

def generateClassLabels(pieceIDs, emotions):
    uniquePieceIDs, pieceIndex = np.unique(pieceIDs, return_inverse=True)
    uniqueEmotions, emotionsID = np.unique(emotions, return_inverse=True)

    counts = np.zeros((len(uniquePieceIDs), len(uniqueEmotions)))
    np.add.at(counts, (pieceIndex, emotionsID), 1)

    multiClassLabels = counts / counts.sum(axis=1, keepdims=True)

    singleClassPieces = np.where((counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1)[0]
    singleClassLabels = np.argmax(counts[singleClassPieces], axis=1)

    return uniqueEmotions, uniquePieceIDs, multiClassLabels, singleClassPieces, singleClassLabels

def initializeModel(ModelClass, num_classes, loss, metric):
    model = ModelClass(num_classes)

    model.compile(
        optimizer="adam",
        loss=loss,
        metrics=[metric]
    )
    return model


def plotHistory(histories, name, metric):
    for key in ["loss", metric]:
        plt.figure()

        for history in histories:
            plt.plot(history[key], color="blue")
            plt.plot(history["val_" + key], color="orange")

        plt.title(f"{name} {key}")
        plt.xlabel("Epoch")
        plt.ylabel(key)
        plt.savefig(f"results/{name}{key}.png")
        plt.show()

def trainModel(ModelClass, name, allPieces, X, y, batch_size, epochs, num_classes, loss, metric, nFolds):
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

        model = initializeModel(ModelClass, num_classes, loss, metric)

        history = model.fit(
            allPieces[X[trainID]], y[trainID],
            validation_data=(allPieces[X[valID]], y[valID]),
            batch_size=batch_size,
            epochs=epochs
        )
        result = model.evaluate(
            allPieces[X[valID]], y[valID],
            verbose=0, return_dict=True
        )

        predictions[valID] = model.predict(allPieces[X[valID]], verbose=0)

        histories.append(history.history)
        scores.append([result["loss"], result[metric]])
        model.save(f"model/savedModels/{name}/fold{foldNum + 1}.keras")
    np.savez(f"results/{name}_predictions.npz", pieces=X, predictions=predictions)
    scores = np.array(scores)

    print(f"{name} validation sesults:")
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
    plt.show()