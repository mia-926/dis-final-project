import json
import time
import urllib.parse
import urllib.request
from wikiart_processing import parse_artwork_data

API_URL = "https://api.smk.dk/api/v1/art/search/"
OUTPUT = "data/comparisons/smk_trimmed.json"
BATCH_SIZE = 2000


def artwork_title(artwork):
    """
    Gets the English title if available (unfortunately not for most). 
    Otherwise, gets the Danish title
    """
    titles = artwork.get("titles") or []

    for entry in titles:
        if entry.get("language", "").lower().startswith("en"):
            return entry.get("title")

    for entry in titles:
        if entry.get("type", "").lower() != "serietitel":
            return entry.get("title")

    return titles[0].get("title") if titles else None


def artwork_artist(artwork):
    """
    Gets the artist(s) of the artwork, separating multiple with a semicolon and space. 
    Returns None if no artist is found. 
    """
    artists = artwork.get("artist") or []
    if isinstance(artists, str):
        return artists
    if artists:
        return "; ".join(artists)
    return None


def creation_period(artwork):
    """
    Gets the creation period of the artwork, returning a string in one of the following formats:
    - "YYYY" if the artwork was created in a single year
    - "YYYY-YYYY" if the artwork was created over a range of years
    It also returns None if no creation period is found.
    """
    dates = artwork.get("production_date") or []
    if not dates:
        return None

    date = dates[0]
    start = date.get("start", "")[:4]
    end = date.get("end", "")[:4]

    if start and end and start != end:
        return f"{start}-{end}"
    if start: 
        return start
    if end:
        return end
    return None 


def fetch_smk_artwork_data_for_comparison():
    """
    Fetches artwork data from the SMK API and saves it to a JSON file. 
    """

    offset = 0
    total = None
    written = 0
    seen = set() # keeps track of seen artworks and avoids duplicates 

    with open(OUTPUT, "w") as output:
        output.write("[\n")

        while total is None or offset < total:
            params = {
                "keys": "*",
                "offset": offset,
                "rows": BATCH_SIZE,
                "lang": "en",
            }
            url = API_URL + "?" + urllib.parse.urlencode(params) # formats the URL automatically with the given parameters
            print(f"Fetching {url}") # TODO comment out for debugging purposes 

            with urllib.request.urlopen(url, timeout=60) as response:
                page = json.load(response)

            artworks = page.get("items", [])
            total = int(page.get("found", total or 0))

            if not artworks:
                break

            # Builds the data structure for the relevant info about each work: 
            for artwork in artworks:
                record = {
                    "title": str(artwork_title(artwork)).upper() if artwork_title(artwork) else None,
                    "artist": str(artwork_artist(artwork)).upper() if artwork_title(artwork) else None,
                    "year_of_creation": str(creation_period(artwork)).upper() if artwork_title(artwork) else None,
                }

                str_record = record["title"] if record["title"] is not None else "" + record["artist"] if record["artist"] is not None else "" + record["year_of_creation"] if record["year_of_creation"] is not None else ""
                if str_record not in seen:
                    if written:
                        output.write(",\n")
                    seen.add(str_record)
                    json.dump(record, output, ensure_ascii=False)
                    written += 1

            # Keeps track of how many records have been retrieved and prints the progress: 
            offset += len(artworks)
            print(f"Retrieved {offset} of {total}") 

        output.write("\n]\n")

    print(f"Saved {written} records to {OUTPUT}")


# TODO remove/reformat later 
fetch_smk_artwork_data_for_comparison() 
parse_artwork_data()
