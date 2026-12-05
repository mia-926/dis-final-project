import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras, constant
import matplotlib.pyplot as plt
import os 
import pickle

#-------------------------------------------------------------------------
#Baseline Model Functions
#These functions all help train, test, and run the Baseline Model
#-------------------------------------------------------------------------

def generateClassLabels(pieceIDs, emotions):
    """This function generates all of the pieces and labels for the Baselines, It also generates the list of unique emotions"""
    #Remember len(pieceIDs) == len(emotions)
    uniquePieceIDs, pieceIndex = np.unique(pieceIDs, return_inverse=True) #Returns all of the unique pieces in train (here being indexes from all pieces), and an array of len(pieceIDs) with the index of where that piece is in uniquePieceIDs
 
    emotions = np.char.lower(np.char.strip(np.asarray(emotions, dtype=str))) #standardize emotions just in case
    uniqueEmotions, emotionsID = np.unique(emotions, return_inverse=True) #Returns all of the unique emotions (9), and an array of len(emotions) with the index of where that emotion is in uniqueEmotions
 

    counts = np.zeros((len(uniquePieceIDs), len(uniqueEmotions))) #Create an empty matrix of the dimensions of the uniquePieces and the unique emotions len(x) x 9
    np.add.at(counts, (pieceIndex, emotionsID), 1) #For each (pieceIndex, emotionsID) this is the index of a piece in uniquePieceIDs and its corresponding emotion in uniqueEmotions. Adding each of these counts how many times each unique piece has each unique emotion

    multiClassLabels = counts / counts.sum(axis=1, keepdims=True) #Normalize it to get the multiClassLabels

    singleClassPieces = np.where((counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1)[0] #Have to remove pieces with tied max classes 
    singleClassLabels = np.argmax(counts[singleClassPieces], axis=1) #Pick the max of the multiClassLabels after removing ties for single class Labels

    return (uniqueEmotions, uniquePieceIDs, multiClassLabels, uniquePieceIDs[singleClassPieces], singleClassLabels)

def initializeModel(ModelClass, num_classes, loss, metric, lr, *, modelArgs=None):
    """Construct and compile a model with optional constructor arguments."""
    model = ModelClass(num_classes, **(modelArgs or {}))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=[metric]
    )
    return model

class ImageBatches(keras.utils.Sequence):
    """This Class defines Image batches with preserves memory allowing training to be ran on any device"""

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
        """Ths function allows the images to be returned in batches"""
        batchID = self.indices[batchNum * self.batch_size:(batchNum + 1) * self.batch_size]
        return self.allPieces[self.X[batchID]], self.y[batchID]

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

#TODO remove nFolds from everywhere
def trainModel(ModelClass, name, allPieces, X, y, batch_size, epochs, num_classes, loss, metric, nFolds, lr, *, modelArgs=None, training_seed=None, prepare_fold=None):
    """This function trains and then saves all types of baseline models"""

    os.makedirs(f"model/savedModels/{name}", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    trainID, valID = train_test_split(np.arange(len(X)), test_size=0.2, random_state=2026) #Create a split for train and validation

    histories = []
    scores = []
    predictions = np.full((len(X), num_classes), np.nan) 
    
    keras.backend.clear_session()
    if training_seed is not None:
        keras.utils.set_random_seed(training_seed)

    model = initializeModel(ModelClass, num_classes, loss, metric, lr, modelArgs=modelArgs) #Initialize the model
    trainData = ImageBatches(allPieces, X, y, trainID, batch_size, shuffle=True) #Place test and validation data into batches
    valData = ImageBatches(allPieces, X, y, valID, batch_size)

    if prepare_fold is not None:
        prepare_fold(model, trainData, valData)

    history = model.fit( #Run the actual fit on the model with this single line nice keras function
        trainData,
        validation_data=valData,
        shuffle=False,
        epochs=epochs,
        callbacks=[
            keras.callbacks.EarlyStopping( #We added early stopping to prevent overfitting
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1
            )
        ]
    )
    result = model.evaluate( #Evaluate the final model
        valData,
        verbose=0, return_dict=True
    )

    predictions[valID] = model.predict(valData, verbose=0)

    #Finally save and print the results
    histories.append(history.history)
    scores.append([result["loss"], result[metric]])
    model.save(f"model/savedModels/{name}/fold{1}.keras")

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

#-------------------------------------------------------------------------
#Latent Model Functions
#These functions all help train, test, and run the LatentSpace Model
#-------------------------------------------------------------------------

def generateLatentClassLabels(pieceIDs, emotions, explanations):    
    """This function generates all of the pieces and labels for the LatentSpace Models, It also uses a predefined constant list of unique emotions"""
    uniquePieceIDs, pieceIndex = np.unique(pieceIDs, return_inverse=True) #Returns all of the unique pieces in train (here being indexes from all pieces), and an array of len(pieceIDs) with the index of where that piece is in uniquePieceIDs

    emotions = np.char.replace(np.char.lower(np.char.strip(np.asarray(emotions, dtype=str))), "_", " ") #Make all of the emotions consistent

    uniqueEmotions = np.array([
        "amusement", "anger", "awe", "contentment", "disgust", "excitement",
        "fear", "sadness", "something else"
    ])

    emotionIndex = {emotion: i for i, emotion in enumerate(uniqueEmotions)} #Returns a lookup table of all of the unique emotions (9) to the index of where that emotion is in uniqueEmotions
    emotionsID = [emotionIndex[emotion] for emotion in emotions] #Returns an array of len(emotions) with the index of where that emotion is in uniqueEmotions

    counts = np.zeros((len(uniquePieceIDs), len(uniqueEmotions)), dtype=np.float32) #same exact counting method as generateClassLabels
    np.add.at(counts, (pieceIndex, emotionsID), 1)

    multiClassLabels = counts / counts.sum(axis=1, keepdims=True) #MultiClassLabels here will be used for emotionLoss

    groupedExplanations = [[] for _ in uniquePieceIDs] #Making 2D Array for explanations

    for i, explanation in zip(pieceIndex, explanations): #Filling this array
        if explanation is not None and str(explanation).strip():
            groupedExplanations[i].append(explanation)


    return uniqueEmotions, uniquePieceIDs, multiClassLabels, groupedExplanations

def initializeLatentModel(ModelClass, allLabels, emotionLossWeight, latentSpaceDimension, temperature, lr):
    """Construct and compile a Latent model with optional constructor arguments."""
    model = ModelClass(allLabels, latentSpaceDimension, temperature, emotionLossWeight)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
    )
    return model

class LatentImageBatches(keras.utils.Sequence):
    """This Class defines Image batches with preserves memory allowing training to be ran on any device"""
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
        """Ths function allows the images, explanations, and their emotion distrubtions to be returned in batches"""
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
    """This function trains and then saves the latent models"""

    os.makedirs(f"model/savedModels/{name}", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    trainID, valID = train_test_split(np.arange(len(X)), test_size=0.1, random_state=2026) #Create a split for train and validation

    histories = []
    scores = []
    predictions = np.full((len(X), latentSpaceDimension), np.nan)

    
    keras.backend.clear_session()

    model = initializeLatentModel(ModelClass, allLabels, emotionLossWeight, latentSpaceDimension, temperatures, lr) #Initialize the model
    trainData = LatentImageBatches(allPieces, X, emotions, explanations, trainID, batch_size, shuffle=True) #Place test and validation data into batches
    valData = LatentImageBatches(allPieces, X, emotions, explanations, valID, batch_size)


    history = model.fit( #run the actual fit on the model with this single line nice keras function
        trainData,
        validation_data=valData,
        shuffle=False,
        epochs=epochs,
        callbacks=[
            keras.callbacks.EarlyStopping( #we added early stopping to prevent overfitting
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1
            )
        ]
    )
    result = model.evaluate( #evaluate the final model
        valData,
        verbose=0, return_dict=True
    )

    imageVectors, textVectors = model.predict(valData, verbose=0)
    predictions[valID] = imageVectors

    #finally save and print the results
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

#-------------------------------------------------------------------------
#Shared Model Functions
#These functions all help train, test, and run the LatentSpace Model
#-------------------------------------------------------------------------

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