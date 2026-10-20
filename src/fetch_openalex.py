"""
fetch_openalex.py

Descarga papers de OpenAlex sobre materiales para fusión nuclear usando
paginación por cursor (OpenAlex permite máximo 100 resultados por llamada)
y guarda el resultado crudo en data/raw/papers_raw.json.

Uso:
    python fetch_openalex.py

Cambia MAX_PAPERS para controlar cuántos papers bajar (los más relevantes primero).
Si defines la variable de entorno OPENALEX_API_KEY, se envía con cada llamada.
"""

import json
import os
import time
from pathlib import Path

import requests

# --- Configuración ---
MAX_PAPERS = 500          # cuántos papers quieres en total
PER_PAGE = 100            # máximo permitido por OpenAlex

BASE_URL = "https://api.openalex.org/works"
SEARCH_TERM = "fusion reactor materials"

FILTER = (
    "has_abstract:true,"
    "publication_year:2010-2026,"
    f"title_and_abstract.search:{SEARCH_TERM}"
)

SELECT_FIELDS = "id,title,abstract_inverted_index,publication_year,primary_location,cited_by_count"

OUTPUT_PATH = Path("data/raw/papers_raw.json")
OPENALEX_KEY = "ZYHKyEbwwPr2lk4rEH8ioX"

def fetch_page(cursor: str) -> dict:
    """Pide una página de resultados a partir del cursor dado."""
    params = {
        "filter": FILTER,
        "sort": "relevance_score:desc",
        "per_page": PER_PAGE,
        "select": SELECT_FIELDS,
        "cursor": cursor,
    }
    api_key = OPENALEX_KEY or os.environ.get("OPENALEX_KEY", "")
    if api_key:
        params["api_key"] = api_key

    response = requests.get(BASE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_papers(max_papers: int) -> dict:
    """Recorre las páginas hasta juntar max_papers o quedarse sin resultados."""
    results = []
    total_disponible = None
    cursor = "*"  # valor inicial que pide OpenAlex para empezar a paginar

    while cursor and len(results) < max_papers:
        data = fetch_page(cursor)
        meta = data.get("meta", {})
        if total_disponible is None:
            total_disponible = meta.get("count", 0)

        page_results = data.get("results", [])
        if not page_results:
            break
        results.extend(page_results)
        print(f"  descargados {len(results)} / {min(max_papers, total_disponible)}")

        cursor = meta.get("next_cursor")  # None cuando ya no hay más páginas
        time.sleep(0.2)                   # pausa corta para no saturar la API

    return {
        "meta": {"count": total_disponible, "downloaded": len(results[:max_papers])},
        "results": results[:max_papers],
    }


def save_raw(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    print(f"Consultando OpenAlex: '{SEARCH_TERM}' (máximo {MAX_PAPERS} papers)...")
    data = fetch_papers(MAX_PAPERS)

    print(f"Papers disponibles en total para esta query: {data['meta']['count']}")
    print(f"Papers descargados: {data['meta']['downloaded']}")

    save_raw(data, OUTPUT_PATH)
    print(f"Guardado en: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()