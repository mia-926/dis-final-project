import os 
from pathlib import Path 
import random 
import csv
import keras 
import numpy 

directory = Path(__file__).parent.parent 
image_path: str = str(directory) + "/data/wikiart" 
text_path: str = str(directory) + "/data/artemis_v0/artemis_dataset_release_v0.csv"

def parse_artwork_data(): 
    """
    Parses the artwork data from the CSV file and returns a list of Artwork objects.
    See documentation for the Artwork class for more information on its structure.

    artemis_dataset is a CSV file of the format: 
    [art_style][painting][emotion][utterance][repetition], 
    where utterence is an explanation for the given emotion. 
    For the purpose of this project, we are concerned with painting, emotion, and utterance. 
    """

    artworks = []
    with open(text_path, "r", newline="", encoding="utf-8") as artemis_dataset:
        reader = csv.reader(artemis_dataset) # using CSV reader to handle potential commas in the explanation column
        next(artemis_dataset) # skips header 

        for line_number, parts in enumerate(reader, start=2):
            print(f"Processing line {line_number}: {parts}")  # Debugging output
            if len(parts) != 5: # each line should have 5 columns
                raise ValueError(f"Line {line_number} has unexpected number of columns: {len(parts)}. Expected 5 columns.")
            
            painting = parts[1]
            emotion = parts[2]
            explanation = parts[3]
            artworks.append(Artwork(painting, emotion, explanation))
            
    return artworks


class Artwork:
    """
    Each Artwork object represents a single artwork entry from the dataset, containing: 
    - painting_path: The path to the image file of the artwork. 
    - emotion: The name of the emotion associated with the artwork. 
    - explanation: The explanation of the emotion associated with the artwork. 

    The class also includes the process_image method, which takes in an image path, 
    resizes and normalizes it, and returns the processed image data as a NumPy array 
    suitable for model input. 

    The processed image is not stored in the object in order to save memory. 
    """

    def __init__(self, painting, emotion, explanation):
        self.painting_path = self.get_image_path(painting) 
        self.emotion = emotion
        self.explanation = explanation 

    def get_image_path(self, painting): 
        """
        Returns the path to the image file of the artwork. 
        """
        subdirectory = painting[0].upper()  # gets the first letter of the painting name 
        return os.path.join(image_path, subdirectory, painting + ".jpg") 

    def process_image(self, image_path):
        """
        Takes in an image path, resizes and normalizes it, and returns the processed image data 
        as a NumPy array suitable for model input. 
        Usage: img_array = self.process_image(self.painting_path) 
        """

        img = keras.utils.load_img(image_path, target_size=(224, 224))
        img_array = keras.utils.img_to_array(img)
        img_batch = numpy.expand_dims(img_array, axis=0) # adds a batch dimension to the image array 
        img_normalized = img_batch / 255.0 # normalizes pixel values to between [0, 1] 
        return img_normalized 


# Picks 20 random artworks from the dataset and prints their information for debugging purposes 
artworks = parse_artwork_data() 
print(f"Parsed {len(artworks)} artworks from the dataset.") 
for x in range(20): 
    artwork = random.choice(artworks) 
    print(f"Artwork: {artwork.painting_path}\n Emotion: {artwork.emotion}\n Explanation: {artwork.explanation}\n\n")
