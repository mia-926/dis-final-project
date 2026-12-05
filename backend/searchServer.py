import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import keras
import numpy as np
from tensorflow import constant

from backend.thumbnails import ROOT, IMAGE_ROOTS, thumbnailPath
from model.latentSpaceModel.latentSpaceModel import latentSpaceModel

#This file implements the backend search functions
#This file can be ran using python -m backend.searchServer 
DATASETS = {"wikiart": ROOT / "data/search", "smk": ROOT / "data/search/smk"}
textEncoders = {}

def loadSearchData(dataPath=Path(__file__).parent.parent / "data/search"):
    """The function loads the preran image vectors, their associated paintings, and the textencoder
       It runs when the server begins and saves this data locally to be used immediatly when needed"""
    dataPath = Path(dataPath)
    with open(dataPath / "paintings.json", encoding="utf-8") as file:
        paintings = {painting["id"]: painting for painting in json.load(file)}

    with np.load(dataPath / "imageVectors.npz", allow_pickle=False) as data:
        imageVectors = data["imageVectors"]
        paintings = [paintings[paintingID] for paintingID in data["ids"]]
        modelPath = data["imageEncoderPath"].item()

    if modelPath not in textEncoders:
        model = keras.models.load_model(
            modelPath, custom_objects={"latentSpaceModel": latentSpaceModel},
            compile=False, safe_mode=False
        )
        textEncoders[modelPath] = model.textEncoder
    imageVectors = np.asarray(imageVectors, dtype=np.float32)
    imageVectors /= np.maximum(np.linalg.norm(imageVectors, axis=1, keepdims=True), 1e-12) #normalize and stop divide by 0
    return {
        "textEncoder": textEncoders[modelPath],
        "imageVectors": imageVectors,
        "paintings": paintings
    }

def searchPaintings(data, searchData):
    """This function is an API which performs the actual image search
        If it is a CNN search it returns the scores ordered by that emotion
        It then returns the emotion ordered High to low

        If it is a Latent Space text search It generates the text vector from the Latent Space model and the prompt
        It then returns the paintings in order of cosine similarity"""
    paintings = searchData["paintings"]
    topN = int(data.get("topN", 100))

    if "emotion" in data:
        scores = np.array([painting["emotionScores"][data["emotion"]] for painting in paintings])
    else:
        prompt = data["prompt"].strip()
        if not prompt:
            raise ValueError("Enter search phrase")
        vector = np.asarray(searchData["textEncoder"](constant([prompt]), training=False))[0]
        vector = vector / max(np.linalg.norm(vector), 1e-12) #normalize and stop divide by 0
        scores = searchData["imageVectors"] @ vector #actual cosine similarity (remember just dot product of normal vectors because A*B = |A||B|cos(Theta) )
    order = np.argsort(-scores, kind="stable")[:topN] #Sort high to low and then return only topN
    return [{**paintings[i], "score": float(scores[i])} for i in order]


#The rest of this file helps actually setup the python sever and allow the API to be accesseed. 
#I borrowed a lot of this code from another project

class SearchHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def sendJson(self, data, status=200):
        self.sendData(json.dumps(data).encode("utf-8"), "application/json", status)

    def sendData(self, body, contentType, status=200):
        try:
            self.send_response(status)
            self.send_header("Content-Type", contentType)
            self.send_header("Content-Length", str(len(body)))
            if contentType == "image/jpeg":
                self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        """This is a get for the images/thumbnails"""
        path = urlsplit(self.path).path
        thumbnail = path.startswith("/api/thumbnails/")
        if thumbnail:
            filename = path.removeprefix("/api/thumbnails/")
        elif path.startswith("/images/"):
            filename = path.removeprefix("/images/")
        else:
            self.sendJson({"error": "Not found"}, 404)
            return

        dataset = "smk" if filename.startswith("smk/") else "wikiart"
        if dataset == "smk":
            filename = filename.removeprefix("smk/")
        imageRoot = IMAGE_ROOTS[dataset]
        imagePath = (imageRoot / unquote(filename)).resolve()
        if not imagePath.is_relative_to(imageRoot.resolve()):
            self.sendJson({"error": "Not found"}, 404)
            return

        try:
            if thumbnail:
                imagePath = thumbnailPath(imagePath, dataset)
            self.sendData(imagePath.read_bytes(), "image/jpeg")
        except (OSError, ValueError):
            self.sendJson({"error": "Image not found"}, 404)

    def do_POST(self):
        """This handles POSTs for the actual search function"""
        if self.path != "/api/search":
            self.sendJson({"error": "Not found"}, 404)
            return

        try:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            dataset = data.get("dataset", "wikiart")
            if dataset not in self.server.searchData:
                self.sendJson({"error": "Generate this collection's search data and restart the backend."}, 503)
                return
            paintings = searchPaintings(data, self.server.searchData[dataset])
            self.sendJson(paintings)
        except (ValueError, KeyError, TypeError, AttributeError):
            self.sendJson({"error": "Invalid search."}, 400)
        except Exception as error:
            print(error)
            self.sendJson({"error": "Could not search paintings."}, 500)


if __name__ == "__main__":
    searchData = {name: loadSearchData(path) for name, path in DATASETS.items()
                  if (path / "imageVectors.npz").exists()}
    with ThreadingHTTPServer(("127.0.0.1", 8000), SearchHandler) as server:
        server.searchData = searchData
        print("Search server running on http://127.0.0.1:8000", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
