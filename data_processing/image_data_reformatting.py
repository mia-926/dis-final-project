from importlib.resources import contents
import os 
from pathlib import Path 
import shutil 
parent_path = Path(__file__).parent.parent 
from tensorflow import keras 

"""
NOTE: The purpose of this script is just to reformat the file structure of the wikiart dataset  
before the data is processed. Additional processing is done in data_processing.py.
"""

# path: str = str(directory) + "/data/testwikiart" 
wikiart_path: str = str(parent_path) + "/data/wikiart" 
alphabet: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" 

# Uncomment for debugging purposes: 
# print("Current working directory:")
# print(os.getcwd())

# First removes the existing subdirectories in the wikiart folder and dump their contents into the main wikiart folder: 
for subitem in os.listdir(wikiart_path): 
    print(f"Directory: {subitem}")
    if subitem[0] != ".": # ignores hidden files and directories 
        subdirectory = os.path.join(wikiart_path, subitem) 
        if os.path.isdir(subdirectory): 
            for file in os.listdir(subdirectory): 
                if file[0] == ".": # removes hidden files 
                    os.remove(os.path.join(subdirectory, file))
                    continue 
                file_path = os.path.join(subdirectory, file) 
                destination = os.path.join(wikiart_path, file)
                if os.path.exists(destination):
                    os.remove(file_path) # removes duplicate images 
                else:
                    shutil.move(file_path, wikiart_path)
            os.rmdir(subdirectory) 

# Then makes 26 subdirectories in the wikiart folder for sorting art alphabetically: 
for letter in alphabet: 
    if not os.path.exists(wikiart_path + "/" + letter): 
        os.mkdir(wikiart_path + "/" + letter) 
        
# Finally adds each image to its respective folder: 
directory = os.fsencode(wikiart_path)
for file in os.listdir(directory): 
    filename = os.fsdecode(file) 
    if filename.endswith(".jpg") or filename.endswith(".jpeg") or filename.endswith(".JPG") or filename.endswith(".JPEG"): 
        first_letter = filename[0] 
        shutil.move(wikiart_path + "/" + filename, wikiart_path + "/" + first_letter.upper() + "/" + filename)
