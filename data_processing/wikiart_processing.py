import os 
from pathlib import Path 
import random 
import csv
import re
import keras 
import numpy as np 
import pandas 
import hashlib 
import pickle 
import json


# The salt is used to randomize the hash values for artwork to ensure both test and train have 
# all Wikiart artworks. This can be checked with the validate_artworks() function. If it returns false for 
# either test or train, then the salt should be changed and the data should be reprocessed. Once it 
# returns true for both test and train, the salt should be kept constant for all future processing.
SALT: str = "a" 

# The split is the percentage of data to be used for training, where the rest is used for testing. 
# For example, a split of 0.8 means 80% of the data is used for training and 20% is used for testing. 
SPLIT: int = 0.8 

# The image_dimensions is the size of the images to be used for training and testing.
# For example, an image_dimensions of 224 means the images will be resized to 224x224 pixels. 
#image_dimensions: int = 224 
IMAGE_DIMENSIONS: int = 224 

# Path data (do not change): 
DIRECTORY = Path(__file__).parent.parent 
image_path: str = str(DIRECTORY) + "/data/wikiart" 
text_path: str = str(DIRECTORY) + "/data/artemis_v0/artemis_dataset_release_v0.csv" 
contrastive_path: str = str(DIRECTORY) + "/data/artemis_v2/Contrastive.csv" 

# Cache for the unique image array, so images only get processed once:
cache_dir = DIRECTORY / "data" / "artemis_v0"
images_cache_path = cache_dir / f"unique_images_{IMAGE_DIMENSIONS}.npy"
names_cache_path = cache_dir / f"unique_images_{IMAGE_DIMENSIONS}_names.pkl"


def parse_wikiart_json(painting):
    """
    Given painting in the format:
    "artist-name_painting-name-year",
    Returns a JSON formatted string: 
    "{"title": "Painting name", "artist": "Artist name", "year_of_creation": "year"}"
    """

    painting_parts = painting.split("_") 
    artist = painting_parts[0].replace("-", " ").upper() # gets the artist  
    remaining = painting_parts[1].split("-")
    title = " ".join(remaining[:-1]).upper() 
    year = remaining[-1] 

    # Additional checking to make sure the year is actually included and formatted correctly: 
    if year[0].isalpha():
        title += " " + year.upper() # adds the first letter of the year to the title name if it is a letter (if no date was given, the last part of the string is actually still part of the painting title and should be included) 
        year = ""
        
    for i in range(len(year)): 
        if not year[i].isdigit(): 
            year = year[:i] # truncates the year at the first non-digit character, which deals with cases such as 1909(1) or cases where the last 
            break

    record = {
        "title": title,
        "artist": artist,
        "year_of_creation": year,
    }

    return record


def append_contrastive_annotations(train, test):
    """
    Adds additional contrastive annotations to the training and testing datasets, keeping the same consistent split 
    both in regards to percentage and actual artworks. The contrastive annotations are read from a CSV file and 
    matched to the corresponding artworks in the training and testing datasets. If the annotation's artwork is not
    found in either the training or testing datasets, it is skipped. 
    """

    painting_splits = {
        artwork.painting_name: ("train", artwork.hash) for artwork in train
    }
    painting_splits.update({
        artwork.painting_name: ("test", artwork.hash) for artwork in test
    })

    matched_train = 0
    matched_test = 0
    unmatched = 0
    with open(contrastive_path, "r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            split_info = painting_splits.get(row["painting"])
            if split_info is None:
                unmatched += 1
                continue

            split_name, painting_hash = split_info
            artwork = Artwork(row["painting"], row["emotion"], row["utterance"], painting_hash)
            if split_name == "train":
                train.append(artwork)
                matched_train += 1
            else:
                test.append(artwork)
                matched_test += 1

    print(f"Contrastive annotations added to train: {matched_train}")
    print(f"Contrastive annotations added to test: {matched_test}")
    print(f"Contrastive annotations skipped (painting absent from v0): {unmatched}")


def parse_artwork_data(): 
    """
    Parses the artwork data from the CSV file and returns two lists of Artwork objects as a tuple, 
    one for training and one for testing, based on the specified split. 
    See documentation for the Artwork class for more information on its structure. 

    artemis_dataset is a CSV file of the format: 
    [art_style][painting][emotion][utterance][repetition], 
    where utterence is an explanation for the given emotion. 
    For the purpose of this project, we are concerned with painting, emotion, and utterance. 
    """

    OUTPUT = "data/comparisons/wikiart_trimmed.json"
    offset = 0 
    written = 0 
    seen = set() # # keeps track of seen artworks and avoids duplicates 
    train = []
    test = []

    with open(text_path, "r", newline="", encoding="utf-8") as artemis_dataset, open(OUTPUT, "w", encoding="utf-8") as wikiart_trimmed: 
        reader = csv.reader(artemis_dataset) # using CSV reader to handle potential commas in the explanation column
        next(artemis_dataset) # skips header 
        wikiart_trimmed.write("[\n")

        for line_number, parts in enumerate(reader, start=2):
            if len(parts) != 5: # each line should have 5 columns
                raise ValueError(f"Line {line_number} has unexpected number of columns: {len(parts)}. Expected 5 columns.")

            # 1. Appends relevant artwork data to the train and test lists: 
            painting = parts[1]
            emotion = parts[2]
            explanation = parts[3]
            hash = hashlib.md5((painting + SALT).encode('utf-8')).hexdigest() # creates a unique hash for each artwork that is consistent across runs 
            normalized_hash = int(hash, 16) / (1 << 128) 
            if normalized_hash > SPLIT: 
                test.append(Artwork(painting, emotion, explanation, normalized_hash))
            else:
                train.append(Artwork(painting, emotion, explanation, normalized_hash))

            # 2. Processes and writes the relevant data to the JSON file for comparison with SMK data: 
            entry = parse_wikiart_json(painting) 

            str_record = entry["title"] if entry["title"] is not None else "" + entry["artist"] if entry["artist"] is not None else "" + entry["year_of_creation"] if entry["year_of_creation"] is not None else ""
            if str_record not in seen:
                if written:
                    wikiart_trimmed.write(",\n")
                seen.add(str_record)
                json.dump(entry, wikiart_trimmed, ensure_ascii=False)
                written += 1

        wikiart_trimmed.write("\n]\n")

    append_contrastive_annotations(train, test)
    return np.array(train), np.array(test)


# def save_data(train, test): 
    """
    Saves the training and testing datasets to a .pkl file for later use. 
    NOTE: this function is commented out due to memory usage issues. As is, it crashes the average computer 
    due to excessive memory use. It is still included in case of future fixes but not usable in its current
    state. 
    """

    # Now that all the data has been validated and is ready to be saved, we can process the images 
    # and save their vector representations. It may take a bit of time: 
    # count: int = 0 # TODO remove 
    # for entry in train: 
    #     print(f"{count}. Processing training image: {entry.painting_name}")
    #     entry.painting = entry.process_image(entry.painting_path) 
    #     count += 1
    # for entry in test: 
    #     print(f"{count}. Processing testing image: {entry.painting_name}")
    #     entry.painting = entry.process_image(entry.painting_path)
    #     count += 1

    # Finally the training and testing datasets are saved to a .pkl file for later use: 
    # with open(str(directory) + "/data/artemis_v0/processed_data_v0.pkl", "wb") as f: 
    #     pickle.dump((train, test), f, protocol=pickle.HIGHEST_PROTOCOL) 


class Artwork:
    """
    Each Artwork object represents a single artwork entry from the dataset, containing: 
    - painting_name: The name of the painting, without additional path data or file extentions. 
    - painting_path: The path to the image file of the artwork. 
    - painting_vector: The vector representation of the artwork, not initialized in the constructor 
      to save processing time. 
    - emotion: The name of the emotion associated with the artwork. 
    - explanation: The explanation of the emotion associated with the artwork. 
    - hash: A unique hash value for the artwork, generated from the painting name and a salt. 
      It is consistent across runs, assuming the salt remains unchanged. Note: The hash is the same 
      for every painting, regardless of the emotion or explanation associated with it. This is intentional 
      in order for all data entries associated with a given painting to be grouped together in either 
      the training or testing set. 

    The class also includes the process_image method, which takes in an image path, 
    resizes and normalizes it, and returns the processed image data as a NumPy array 
    suitable for model input. 

    The processed image is not stored in the object in order to save memory and time. 
    """

    over_threshold: int = 0 # class variable to keep track of the number of artworks with hash > threshold 
    total_entries: int = 0 # class variable to keep track of the total number of entries processed 


    def __init__(self, painting, emotion, explanation, hash):
        self.painting_name = painting 
        self.painting_path = self.get_image_path(painting) 
        self.painting = None # placeholder for the vector representation of the artwork, to be initialized later 
        self.emotion = emotion
        self.explanation = explanation 
        self.hash = hash 
        Artwork.total_entries += 1 
        if self.hash > SPLIT: 
            Artwork.over_threshold += 1 


    @staticmethod
    def determine_split_accuracy(): 
        """
        Prints the expected and actual values for the number of entries selected as training vs. test data.
        Used for validation and debugging purposes. 
        """

        training_data_expected = int(Artwork.total_entries * SPLIT)
        test_data_expected = Artwork.total_entries - training_data_expected
        training_data_actual = Artwork.total_entries - Artwork.over_threshold
        test_data_actual = Artwork.over_threshold
        training_data_percentage = (training_data_actual / Artwork.total_entries) * 100
        test_data_percentage = (test_data_actual / Artwork.total_entries) * 100

        print(f"Total entries processed: {Artwork.total_entries}\n")
        print(f"Expected split: {SPLIT * 100:.2f}% training, {(1 - SPLIT) * 100:.2f}% test") 
        print(f"(Expected: {training_data_expected} training, {test_data_expected} test)\n")
        print(f"Actual split: {training_data_percentage:.2f}% training, {test_data_percentage:.2f}% test")
        print(f"(Actual: {training_data_actual} training, {test_data_actual} test)\n") 


    @staticmethod 
    def validate_artworks(training_data, testing_data): 
        """
        Given a list of training and testing Artwork objects, validate_artwork returns a list of 
        any overlapping paintings between the two sets. Ideally, this list should be empty. 
        """ 

        training_paintings: set = {artwork.painting_name for artwork in training_data}
        testing_paintings: set = {artwork.painting_name for artwork in testing_data}

        return training_paintings.intersection(testing_paintings) 


    def get_image_path(self, painting): 
        """
        Returns the path to the image file of the artwork. 
        """

        subdirectory = painting[0].upper()  # gets the first letter of the painting name 
        return os.path.join(image_path, subdirectory, painting + ".jpg") 
    

    def process_image(self, image_path):
        """
        Takes in an image path, resizes and normalizes it, and returns the processed image data 
        as a NumPy array suitable for model input. The result of this function should be assigned to
        the variable self.painting in the Artwork object: 
        self.painting = self.process_image(self.painting_path) 
        """

        img = keras.utils.load_img(image_path, target_size=(IMAGE_DIMENSIONS, IMAGE_DIMENSIONS))
        img_array = keras.utils.img_to_array(img)
        img_batch = np.expand_dims(img_array, axis=0) # adds a batch dimension to the image array 
        img_normalized = img_batch / 255.0 # normalizes pixel values to between [0, 1] 
        return img_normalized 

    def get_image(self, images):
        """
        Returns this artwork's image from the shared unique image array, normalized to [0, 1]
        and with a batch dimension, in the same format process_image() returns.
        """

        return np.expand_dims(images[self.painting].astype(np.float32) / 255.0, axis=0)


def assign_image_indices(train, test):
    """
    Builds a sorted list of unique painting names and gives each Artwork an image index
    pointing into that list (and the matching row of the unique image array)
    """

    painting_names = sorted({artwork.painting_name for artwork in train} |
                            {artwork.painting_name for artwork in test})
    painting_to_index = {name: i for i, name in enumerate(painting_names)}

    for artwork in train:
        artwork.painting = painting_to_index[artwork.painting_name]
    for artwork in test:
        artwork.painting = painting_to_index[artwork.painting_name]

    return painting_names


def build_unique_images(painting_names):
    """
    Processes every unique painting once and writes the images to a .npy file on disk.
    Images are stored as uint8 (0-255)
    """

    paths = [os.path.join(image_path, name[0].upper(), name + ".jpg") for name in painting_names]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:5]}")

    partial_path = images_cache_path.with_suffix(".partial.npy")
    images = np.lib.format.open_memmap(
        partial_path, mode="w+", dtype=np.uint8,
        shape=(len(painting_names), IMAGE_DIMENSIONS, IMAGE_DIMENSIONS, 3))

    for i, path in enumerate(paths):
        img = keras.utils.load_img(path, target_size=(IMAGE_DIMENSIONS, IMAGE_DIMENSIONS))
        images[i] = np.asarray(img, dtype=np.uint8)
        if i % 1000 == 0:
            print(f"Processed {i}/{len(paths)} images")

    images.flush()
    del images
    os.replace(partial_path, images_cache_path)

    with open(names_cache_path, "wb") as f:
        pickle.dump(painting_names, f)


def load_unique_images(painting_names, rebuild=False):
    """
    Returns the unique image array building it the first time and 
    loading it from disk after that. It loads as a read-only memory map,
    so rows are only read from disk when you access them.
    """

    if not rebuild and images_cache_path.exists() and names_cache_path.exists():
        with open(names_cache_path, "rb") as f:
            cached_names = pickle.load(f)
        if cached_names == painting_names:
            print(f"Loading cached images from {images_cache_path}")
            return np.load(images_cache_path, mmap_mode="r")
        print("Cached images don't match the current dataset, rebuilding...")

    build_unique_images(painting_names)
    return np.load(images_cache_path, mmap_mode="r")


def process_data(): 
    """
    Assembles the training and testing datasets, determines the split accuracy, validates that there 
    are no overlapping artworks, returns everything in the form of two lists (train, test) to feed into the model. 
    All artwork paths in the lists can be transfored into vectors using the process_image() method. 
    """

    verbose: bool = True 
    train, test = parse_artwork_data()

    paths = {artwork.painting_path for data in (train, test) for artwork in data}
    missing = {path for path in paths if not os.path.exists(path)}
    if missing:
        print(f"Skipping {len(missing)} missing images, e.g. {sorted(missing)[:5]}")

    train = np.array([artwork for artwork in train 
                    if artwork.painting_path not in missing])

    test = np.array([artwork for artwork in test 
                    if artwork.painting_path not in missing])

    if len(train) == 0 or len(test) == 0:
        raise ValueError("No images left in the training or testing set. Check the dataset paths.")
    
    print(f"Parsed {len(train)} artworks for training and {len(test)} for testing.") 

    if verbose: 
        print("Picking 20 random artworks from the training set\n") 
        for x in range(20): 
            artwork = random.choice(train) 
            print(f"Artwork: {artwork.painting_path}\n Emotion: {artwork.emotion}\n Explanation: {artwork.explanation}\n Hash: {artwork.hash}\n\n") 

        print("Picking 20 random artworks from the test set\n") 
        for x in range(20): 
            artwork = random.choice(test) 
            print(f"Artwork: {artwork.painting_path}\n Emotion: {artwork.emotion}\n Explanation: {artwork.explanation}\n Hash: {artwork.hash}\n\n") 

    Artwork.determine_split_accuracy() 

    overlapping_artwork = Artwork.validate_artworks(train, test) 
    if overlapping_artwork: 
        print(f"Overlapping artworks: {overlapping_artwork}") 
        raise ValueError(f"{len(overlapping_artwork)} overlapping artworks found between training and testing datasets.")
    print("No overlapping artworks found between training and testing datasets.") 

    painting_names = assign_image_indices(train, test)
    images = load_unique_images(painting_names)
    return train, test, images
