import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote

from PIL import Image, ImageOps

ROOT = Path(__file__).parent.parent
IMAGES = ROOT / "data/wikiart"
IMAGE_ROOTS = {"wikiart": IMAGES, "smk": ROOT / "data/smk_art/images"}
CACHE = ROOT / ".cache/thumbnails/360"

#This file defines the Thumbnails for the search engine which makes the search much faster

def thumbnailPath(imagePath, dataset="wikiart"):
    """This function returns the thumbnail path of the given painting
       If the thumbnail has already been made it returns the cached copy straight away
       Otherwise it creates the thumbnail"""
    cacheRoot = CACHE if dataset == "wikiart" else CACHE / dataset
    outputPath = cacheRoot / imagePath.relative_to(IMAGE_ROOTS[dataset])
    if outputPath.exists():
        return outputPath

    outputPath.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(imagePath) as image:
        image.draft("RGB", (360, 360))
        image = ImageOps.exif_transpose(image)
        image.thumbnail((360, 360))
        with NamedTemporaryFile(dir=outputPath.parent, suffix=".jpg", delete=False) as file:
            image.convert("RGB").save(file, format="JPEG", quality=75)
    Path(file.name).replace(outputPath)
    return outputPath

#running this file directly creates the thumbnails for wikiart in the search data

if __name__ == "__main__":
    with open(ROOT / "data/search/paintings.json") as file:
        paintings = json.load(file)
    paths = [IMAGES / unquote(painting["imageUrl"].removeprefix("/images/")) for painting in paintings]
    with ThreadPoolExecutor(max_workers=16) as pool:
        pool.map(thumbnailPath, paths)