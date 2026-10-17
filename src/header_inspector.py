"""
inspect_headings.py

Diagnóstico sobre data/processed/fulltext.json:
  1. Los encabezados de sección más frecuentes en t0do el corpus.
  2. Los encabezados de cada paper que NO tiene sección Results detectada.

Sirve para decidir qué palabras agregar a SECTION_KEYWORDS en fetch_fulltext.py.

Uso:
    python inspect_headings.py
"""

import json
import re
from collections import Counter
from pathlib import Path

PATH = Path("data/processed/fulltext.json")


def normalize(heading: str) -> str:
    """Quita numeración ('3.', '2.1', 'III.') y pasa a minúsculas para poder contar."""
    h = heading.lower().strip()
    h = re.sub(r"^[\divxl]+(\.\d+)*[.)]?\s*", "", h)
    return h


def main():
    docs = json.loads(PATH.read_text(encoding="utf-8"))
    print(f"Documentos: {len(docs)}")
    print(f"Con Results: {sum(1 for d in docs if d['results'])}")
    print(f"Con Conclusions: {sum(1 for d in docs if d['conclusions'])}\n")

    # set(...) para contar cada encabezado una sola vez por documento
    counter = Counter()
    for d in docs:
        counter.update({normalize(h) for h in d["all_headings"] if h})

    print("== Encabezados más frecuentes (documentos que lo contienen) ==")
    for heading, n in counter.most_common(40):
        print(f"{n:3d}  {heading}")

    print("\n== Papers sin Results: sus encabezados ==")
    for d in docs:
        if not d["results"]:
            print(f"\n{d['id']}")
            for h in d["all_headings"]:
                print(f"   - {h}")


if __name__ == "__main__":
    main()