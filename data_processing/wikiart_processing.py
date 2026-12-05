import os 
from pathlib import Path 
import random 
import csv
import re
import keras 
import numpy as np 
import pandas 
import hashlib 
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

SAVED_IMAGES = Path(text_path).with_name(f"unique_images_{IMAGE_DIMENSIONS}.npy")
SAVED_NAMES = SAVED_IMAGES.with_name(f"{SAVED_IMAGES.stem}_names.json")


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
    seen = set() # keeps track of seen artworks and avoids duplicates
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

def assign_image_indices(train, test):
    """
    Builds a sorted list of unique artwork names and gives each Artwork an image index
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


def load_unique_images(painting_names):
    """
        gives training one resized image per painting
        when annotations refer to the same painting, they share
        the painting's images so it isn't loaded more than once
    """
    if SAVED_IMAGES.exists() and SAVED_NAMES.exists():
        with SAVED_NAMES.open(encoding="utf-8") as file:
            saved_names = json.load(file)
        if saved_names == painting_names:
            return np.load(SAVED_IMAGES, mmap_mode="r")

    size = (IMAGE_DIMENSIONS, IMAGE_DIMENSIONS)
    images = np.empty((len(painting_names), *size, 3), dtype=np.uint8)
    for index, name in enumerate(painting_names):
        path = Path(image_path) / name[0].upper() / f"{name}.jpg"
        with keras.utils.load_img(path, target_size=size) as image:
            images[index] = image

    # saves artwork names in a JSON in the same order as the artworks
    SAVED_NAMES.unlink(missing_ok=True)
    np.save(SAVED_IMAGES, images)
    with SAVED_NAMES.open("w", encoding="utf-8") as file:
        json.dump(painting_names, file, indent=2)

    return np.load(SAVED_IMAGES, mmap_mode="r")


def process_data(): 
    """
    Assembles the training and testing datasets, determines the split accuracy, validates that there 
    are no overlapping artworks, returns everything in the form of two lists (train, test) to feed into the model. 
    """

    verbose: bool = True 
    train, test = parse_artwork_data()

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
    print("No overlapping artworks found between training and testing datasets.") 

    painting_names = assign_image_indices(train, test)
    images = load_unique_images(painting_names)
    return train, test, images
