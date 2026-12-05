import json
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from http.client import HTTPException
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

from PIL import Image
from data_processing.smk_art_processing import API_URL, artwork_title, artwork_artist

#This file allows for the download of the SMK art from their API for the search engine

DIRECTORY = Path(__file__).parent.parent / "data/smk_art"

def fetchPaintings():
    """This function loads individual paintings from the SMK API into a python object for saving"""
    paintings = {}
    offset = 0
    while True:
        #This is the actual API call, it returns paintings in pages, it requires an offset to get the correct page
        params = {
            "keys": "*", "filters": "[has_image:true]",
            "rows": 500, "offset": offset, "lang": "en", "sort": "object_number",
            "fields": "object_number,titles,artist,image_thumbnail,frontend_url,rights"
        }
        with urlopen(API_URL + "?" + urlencode(params), timeout=60) as response:
            page = json.load(response)
        
        for artwork in page["items"]:
            if not artwork.get("image_thumbnail"): #Skip paintings without an image (Many in the SMK dont have images)
                continue

            paintingID = artwork["object_number"]
            filename = quote(paintingID, safe="") + ".jpg"
            #Each unique painting ID is filled with the painting information
            paintings[paintingID] = {
                "id": paintingID,
                "title": artwork_title(artwork) or paintingID,
                "artist": artwork_artist(artwork) or "Unknown artist",
                "imageUrl": "/images/smk/" + quote(filename),
                "filename": filename,
                "downloadUrl": artwork["image_thumbnail"],
                "sourceUrl": artwork.get("frontend_url"),
                "rights": artwork.get("rights")
            }
        offset += len(page["items"])
        #End loop when offset greater than pages or pages is empty
        if offset >= page["found"] or not page["items"]:
            break
    return list(paintings.values())


def downloadPainting(painting):
    """This function downloads the actual painting images from their associated location"""
    path = DIRECTORY / "images" / painting["filename"]
    if path.exists(): #Skip already downloaded paintings
        return painting
    for attempt in range(3): #Only try to download 3 times in case their is internet issue etc want to try multiple times
        try:
            with urlopen(quote(painting["downloadUrl"], safe=":/?=&!%,"), timeout=60) as response:
                imageData = response.read()
            with Image.open(BytesIO(imageData)) as image:
                image.verify()
            path.with_suffix(".part").write_bytes(imageData)
            path.with_suffix(".part").replace(path)
            return painting
        except (OSError, ValueError, HTTPException) as error:
            if attempt == 2: #2 is last of range 3
                print(f"Could not download {painting['id']}: {error}", flush=True)
            else:
                time.sleep(1)


def downloadSMK():
    """This function is ran to actually download all of the SMK pieces and their meta data. """
    (DIRECTORY / "images").mkdir(parents=True, exist_ok=True)
    catalog = DIRECTORY / "catalogAll.json"
    if catalog.exists(): #use existing jason of all paintings if it exists
        paintings = json.loads(catalog.read_text())
    else: #create a new one and save it using fetchPaintings if it doesnt
        paintings = fetchPaintings()
        catalog.write_text(json.dumps(paintings, ensure_ascii=False, indent=4), encoding="utf-8")

    downloaded = []
    #Actual download all of the paintings in that catalog using the downloadPainting
    with ThreadPoolExecutor(max_workers=64) as pool:
        for i, painting in enumerate(pool.map(downloadPainting, paintings), 1):
            if painting:
                downloaded.append(painting)
    (DIRECTORY / "paintings.json").write_text(json.dumps(downloaded, ensure_ascii=False, indent=4), encoding="utf-8")
    return downloaded