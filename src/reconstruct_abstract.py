"""
reconstruct_abstracts.py

Lee data/raw/papers_raw.json (la salida de fetch_openalex.py), reconstruye
el texto plano de cada abstract a partir de su abstract_inverted_index,
y guarda un JSON procesado más simple en data/processed/papers.json

Uso:
    python reconstruct_abstracts.py
"""

import json
from pathlib import Path

RAW_PATH = Path("data/raw/papers_raw.json")
OUTPUT_PATH = Path("data/processed/papers.json")


def reconstruct_abstract(inverted_index: dict) -> str:
    """
    Convierte un abstract_inverted_index de OpenAlex en texto plano.

    inverted_index tiene la forma {"palabra": [pos1, pos2, ...], ...}
    porque una misma palabra puede aparecer varias veces en el abstract.
    """
    if not inverted_index:
        return ""

    # Paso 1: encontrar la posición máxima para saber el largo del abstract
    max_pos = max(pos for positions in inverted_index.values() for pos in positions)

    # Paso 2: crear un arreglo vacío de ese tamaño
    words = [""] * (max_pos + 1)

    # Paso 3: colocar cada palabra en todas sus posiciones
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word

    # Paso 4: unir con espacios
    return " ".join(words)


def extract_venue(work: dict) -> str:
    """Extrae el nombre de la revista, manejando el caso de que venga vacío."""
    primary_location = work.get("primary_location") or {}
    source = primary_location.get("source") or {}
    return source.get("display_name", "")


def process_papers(raw_data: dict) -> list:
    processed = []
    for work in raw_data.get("results", []):
        inverted_index = work.get("abstract_inverted_index")
        abstract_text = reconstruct_abstract(inverted_index)

        # Si no hay abstract reconstruible, se descarta (no sirve para el pipeline)
        if not abstract_text.strip():
            continue

        processed.append({
            "id": work.get("id"),
            "title": work.get("title"),
            "abstract": abstract_text,
            "publication_year": work.get("publication_year"),
            "venue": extract_venue(work),
            "cited_by_count": work.get("cited_by_count"),
        })

    return processed


def main():
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    processed = process_papers(raw_data)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=2)

    print(f"Papers con abstract válido: {len(processed)} de {len(raw_data.get('results', []))}")
    print(f"Guardado en: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()

