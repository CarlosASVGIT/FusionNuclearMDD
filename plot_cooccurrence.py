import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent

VECTORS_PATH = (
    BASE_DIR / "src" / "data" / "processed"
    / "material_vectors.json"
)

with open(VECTORS_PATH, encoding="utf-8") as f:
    data = json.load(f)

features = [
    feature.split(":", 1)[1]
    for feature in data["features"]
]

# Ordenar materiales por cantidad de artículos
materials = sorted(
    data["paper_counts"],
    key=data["paper_counts"].get,
    reverse=True
)

df = pd.DataFrame(
    [data["vectors"][m] for m in materials],
    index=materials,
    columns=features
)

plt.figure(figsize=(16, 12))

ax = sns.heatmap(
    df,
    cmap="Blues",
    annot=True,
    fmt="d",
    linewidths=0.3,
    annot_kws={"size": 8},
    cbar_kws={"label": "Co-occurrence frequency"}
)

# Separación entre aplicaciones y propiedades
ax.axvline(9, color="black", linewidth=2)

plt.title("Material-Feature Co-occurrence Matrix")
plt.xlabel("Applications and Properties")
plt.ylabel("Materials")

plt.xticks(rotation=60, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "cooccurrence_matrix.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "cooccurrence_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()