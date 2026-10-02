import json
import string
from pathlib import Path

RAW_PATH = Path("data/raw/papers_raw.json")

def build_co_occurrence_list (inverted_index: dict) -> list[dict]:
    """
        Builds a co-occurrence list from an inverted index.
        Returns a list of dictionaries containing term pairs and document details.
    """
    co_occurrences = []
    terms = list(inverted_index.keys())

    # Iterate through all unique pairs of terms
    for term1, term2 in combinations(terms, 2):
        docs1 = set(inverted_index[term1])
        docs2 = set(inverted_index[term2])

        # Find documents where both terms co-occur
        common_docs = sorted(list(docs1.intersection(docs2)))

        if common_docs:
            co_occurrences.append({
                "term1": term1,
                "term2": term2,
                "common_docs": common_docs,
                "only_term1": sorted(list(docs1 - docs2)),
                "only_term2": sorted(list(docs2 - docs1))
            })

    return co_occurrences