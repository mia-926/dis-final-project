import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote

from PIL import Image, ImageOps

ROOT = Path(__file__).parent.parent
IMAGES = ROOT / "data/wikiart"
CACHE = ROOT / ".cache/thumbnails/360"


def thumbnailPath(imagePath):
    outputPath = CACHE / imagePath.relative_to(IMAGES)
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


if __name__ == "__main__":
    with open(ROOT / "data/search/paintings.json") as file:
        paintings = json.load(file)
    paths = [IMAGES / unquote(painting["imageUrl"].removeprefix("/images/")) for painting in paintings]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, _ in enumerate(pool.map(thumbnailPath, paths), 1):
            if i % 100 == 0 or i == len(paths):
                print(f"Thumbnails: {i}/{len(paths)}", flush=True)
