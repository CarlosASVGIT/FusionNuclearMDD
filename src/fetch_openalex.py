"""
fetch_openalex.py

Descarga hasta 100 papers de OpenAlex sobre materiales para fusión nuclear
y guarda el resultado crudo (sin procesar) en data/raw/papers_raw.json.

Uso:
    python fetch_openalex.py
"""

import json
import requests
from pathlib import Path

# --- Configuración de la query ---
BASE_URL = "https://api.openalex.org/works"

# Ajusta el término de búsqueda aquí si más adelante decides ampliarlo con OR
SEARCH_TERM = "fusion reactor materials"

FILTER = (
    f"has_abstract:true,"
    f"publication_year:2010-2026,"
    f'title_and_abstract.search:{SEARCH_TERM}'
)

# Campos que realmente necesitas — mantiene la respuesta liviana
SELECT_FIELDS = "id,title,abstract_inverted_index,publication_year,primary_location,cited_by_count"

PARAMS = {
    "filter": FILTER,
    "sort": "relevance_score:desc",
    "per_page": 100,          # el máximo permitido por página; con 100 papers, una sola llamada alcanza
    "select": SELECT_FIELDS,
    # Buena práctica citada por OpenAlex: incluir un correo identifica tus llamadas
    # y te mete en un "pool" más rápido de la API. Opcional pero recomendado.
    # "mailto": "tu_correo@ejemplo.com",
}

OUTPUT_PATH = Path("data/raw/papers_raw.json")


def fetch_papers() -> dict:
    """Hace la llamada a la API y devuelve la respuesta ya parseada como dict."""
    response = requests.get(BASE_URL, params=PARAMS, timeout=30)
    response.raise_for_status()  # lanza excepción si el status no es 200
    return response.json()


def save_raw(data: dict, path: Path) -> None:
    """Guarda el JSON crudo a disco, creando la carpeta si no existe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    print(f"Consultando OpenAlex con el término: '{SEARCH_TERM}'...")
    data = fetch_papers()

    results = data.get("results", [])
    total_disponible = data.get("meta", {}).get("count", 0)

    print(f"Papers disponibles en total para esta query: {total_disponible}")
    print(f"Papers descargados en esta llamada: {len(results)}")

    save_raw(data, OUTPUT_PATH)
    print(f"Guardado en: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()