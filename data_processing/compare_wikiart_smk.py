import ijson
import json
import re
import unicodedata
from collections import defaultdict


SMK_FILE = "data/comparisons/smk_trimmed.json"
WIKIART_FILE = "data/comparisons/wikiart_trimmed.json"
OUTPUT_FILE = "data/comparisons/match_confidence.json"
CONFIDENCE_THRESHOLD = 4 # change here to adjust the threshold for what is considered a match and recorded in the output file 


# A few easy Danish—English translations: 
DANISH_TO_ENGLISH = {
    "peters": "peter",
    "paulus": "paul",
    "martyrium": "martyrdom",
    "kristi": "christ",
    "foedsel": "birth",
    "doed": "death",
}

STOP_WORDS = {
    "a", "an", "and", "of", "the", "in", "on", "at", "to", "for", "with", "saint", "saints", "st", # English
    "af", "og", "den", "det", "de", "en", "et", "i", "paa", "til", "med", # Danish
}


def read_records(path):
    """Reads JSON file."""
    with open(path, "rb") as f:
        yield from ijson.items(f, "item")


def fold_text(value):
    """Normalizes text for comparison."""
    text = str(value or "").casefold()
    text = unicodedata.normalize("NFKD", text)
    return "".join(char for char in text if not unicodedata.combining(char))


def artist_keys(value):
    """Normalizes artist names and splits joint artist names separated by semicolons."""
    if isinstance(value, list):
        names = value
    else:
        names = str(value or "").split(";")

    keys = set()
    for name in names:
        key = re.sub(r"[^a-z0-9]+", " ", fold_text(name)).strip()
        if key and key not in {"unknown", "none", "n a"}:
            keys.add(key)

    return keys


def title_tokens(title):
    """Normalizes title words, removes common fillers, and applies some basic translations."""
    words = re.findall(r"[a-z0-9]+", fold_text(title))
    normalized = []

    for word in words:
        word = DANISH_TO_ENGLISH.get(word, word)
        if word not in STOP_WORDS:
            normalized.append(word)

    return normalized


def year_interval(value):
    """Returns a year or range of years as a tuple: (start, end) where start <= end, returning None if no year is found."""
    years = [
        int(number)
        for number in re.findall(r"(?<!\d)\d{3,4}(?!\d)", str(value or "")) 
        if 1000 <= int(number) <= 2100
    ]

    if not years:
        return None

    if len(years) == 1:
        return years[0], years[0]

    return min(years[0], years[1]), max(years[0], years[1])


def intervals_overlap(first, second):
    """Returns True if two year intervals share at least one year."""
    return first[0] <= second[1] and first[1] >= second[0]


def build_artist_dictionary(path):
    """
    Builds a dictionary of artists and their artworks, where each artist maps to a dictionary 
    containing lists of titles of their artworks and their years of creation. Artworks and years 
    are correlated by their index: 

    normalized artist -> {"titles": [], "years": []}
    """
    artist_dictionary = defaultdict(lambda: {"titles": [], "years": []})

    for artwork in read_records(path):
        title = artwork.get("title", "")
        year = artwork.get("year_of_creation", "")
        artists = artist_keys(artwork.get("artist"))

        for artist in artists:
            artist_dictionary[artist]["titles"].append(title)
            artist_dictionary[artist]["years"].append(year)

    return artist_dictionary


def confidence_for(artwork, artist_dictionary):
    """
    Returns a confidence score from 0 to 4 for one artwork. Scores are determined by the following criteria: 
    0: No artist found 
    1. Artist found 
    2. Artist and year found 
    3. Artist, year, and at least one meaningful keyword in the title found
    4. Artist, year, and full title match found (accounting for normalization and basic translation)
    """

    candidate_groups = [
        artist_dictionary[key]
        for key in artist_keys(artwork.get("artist"))
        if key in artist_dictionary
    ]

    if not candidate_groups:
        return 0

    # 1. Artist found: 
    best_score = 1  
    target_year = year_interval(artwork.get("year_of_creation"))

    if target_year is None:
        return best_score

    target_tokens = title_tokens(artwork.get("title", ""))

    for group in candidate_groups:
        for candidate_title, candidate_year in zip(
            group["titles"], group["years"]
        ):
            candidate_interval = year_interval(candidate_year)

            if candidate_interval is None:
                continue
            if not intervals_overlap(target_year, candidate_interval):
                continue

            # 2. Artist and year found: 
            best_score = max(best_score, 2) 

            candidate_tokens = title_tokens(candidate_title)
            if not target_tokens or not candidate_tokens:
                continue

            # 4. Artist, year, and full title match found (accounting for normalization and basic translation): 
            if set(target_tokens) == set(candidate_tokens):
                return 4  # Artist, year, and full title match

            # 3. Artist, year, and at least one meaningful keyword in the title found: 
            if set(target_tokens) & set(candidate_tokens):
                best_score = max(best_score, 3)

    return best_score


def compare_files(smk_path, wikiart_path):
    """
    Compares two JSON files of artwork data and returns a list of matches with confidence scores.
    """
    artist_dictionary = build_artist_dictionary(smk_path)
    results = []

    for artwork in read_records(wikiart_path):
        confidence = confidence_for(artwork, artist_dictionary)

        # One row for every artwork in the second file:
        # [title, artist, year, confidence]
        if confidence >= CONFIDENCE_THRESHOLD: # only includes matches with confidence equal to or greater than the threshold 
            results.append([
                artwork.get("title", ""),
                artwork.get("artist", ""),
                artwork.get("year_of_creation", ""),
                confidence,
            ])

    return results


matches = compare_files(SMK_FILE, WIKIART_FILE)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(matches, f, ensure_ascii=False, indent=2)

print(f"Compared {len(matches)} artworks, saving to {OUTPUT_FILE}") # TODO remove/reformat later 
