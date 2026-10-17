"""
build_corpus.py

Une los abstracts (papers.json) y las secciones de texto completo (fulltext.json)
en un solo archivo, data/processed/corpus.json, con una entrada por fragmento de texto:

    {"paper_id": "W123", "source": "abstract" | "results" | "conclusions" | "roadmap", "text": "..."}

La fuente queda marcada para poder filtrar o comparar después sin rehacer nada.

Uso:
    python build_corpus.py
"""

import json
from pathlib import Path

PAPERS_PATH = Path("data/processed/papers.json")
FULLTEXT_PATH = Path("data/processed/fulltext.json")
OUTPUT_PATH = Path("data/processed/corpus.json")

# Secciones de fulltext.json que se incorporan al corpus
SECTIONS = ["results", "conclusions", "roadmap"]


def short_id(openalex_url: str) -> str:
    """'https://openalex.org/W123' -> 'W123'"""
    return openalex_url.rstrip("/").split("/")[-1]


def main():
    papers = json.loads(PAPERS_PATH.read_text(encoding="utf-8"))
    fulltext = json.loads(FULLTEXT_PATH.read_text(encoding="utf-8"))

    corpus = []

    for p in papers:
        corpus.append({
            "paper_id": short_id(p["id"]),
            "source": "abstract",
            "text": p["abstract"],
        })

    for doc in fulltext:
        for section in SECTIONS:
            text = (doc.get(section) or "").strip()
            if text:
                corpus.append({
                    "paper_id": doc["id"],
                    "source": section,
                    "text": text,
                })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Fragmentos de texto en el corpus: {len(corpus)}")
    for source in ["abstract"] + SECTIONS:
        items = [c for c in corpus if c["source"] == source]
        words = sum(len(c["text"].split()) for c in items)
        print(f"  {source:12s} {len(items):4d} fragmentos | {words:7d} palabras")
    print(f"Guardado en: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()