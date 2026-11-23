import numpy as np
from sklearn.model_selection import KFold
from tensorflow import keras
import matplotlib.pyplot as plt

def generateClassLabels(pieces, emotions):
    uniquePieces, pieceIndex = np.unique(pieces, return_inverse=True)
    uniqueEmotions, emotionsID = np.unique(emotions, return_inverse=True)
    counts = np.zeros((len(uniquePieces), len(uniqueEmotions)))
    np.add.at(counts, (pieceIndex, emotionsID), 1)  
    multiClassLabels = counts / counts.sum(axis=1, keepdims=True)
    singleClassPieces = uniquePieces[(counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1]
    singleClassLabels = np.argmax(counts[(counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1], axis=1)

    return (uniqueEmotions, uniquePieces, multiClassLabels, singleClassPieces, singleClassLabels)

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

def trainModel(ModelClass, name, X, y, batch_size, epochs, num_classes, loss, metric, nFolds):
    kfold = KFold(n_splits=nFolds, shuffle=True, random_state=2026)

    histories = []
    scores = []
    
    for foldNum, (trainID, valID) in enumerate(kfold.split(X)):
        keras.backend.clear_session()

        model = initializeModel(ModelClass, num_classes, loss, metric)

        history = model.fit(
            X[trainID], y[trainID],
            validation_data=(X[valID], y[valID]),
            batch_size=batch_size,
            epochs=epochs
        )
        result = model.evaluate(
            X[valID], y[valID],
            verbose=0, return_dict=True
        )

        histories.append(history.history)
        scores.append([result["loss"], result[metric]])

        model.save(f"model/savedModels/{name}/fold{foldNum + 1}.keras")

    scores = np.array(scores)

    print(f"{name} validation sesults:")
    print(f"Loss: {scores[:, 0].mean()} +/- {scores[:, 0].std()}")
    print(f"Accuracy: {scores[:, 1].mean()} +/- {scores[:, 1].std()}")

    plotHistory(histories, name, metric)
    return scores

