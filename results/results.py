import numpy as np

#loaded_model = keras.saving.load_model("model.keras")


def get_scores_from_npy(file_name):
    scores = np.load(file_name)

    print(scores)
    return scores


get_scores_from_npy("results/TransferClassBaseline_0.001_scores.npy")