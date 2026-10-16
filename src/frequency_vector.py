import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


# Rutas de los diccionarios
applications_path = BASE_DIR / "dictionaries" / "applications.json"
properties_path = BASE_DIR / "dictionaries" / "properties.json"

# Cargar diccionarios
with open(applications_path, "r", encoding="utf-8") as file:
    applications = json.load(file)

with open(properties_path, "r", encoding="utf-8") as file:
    properties = json.load(file)

# Obtener el count del diccionario de aplicaciones
count_applications = len(applications)
# Obtener el count del diccionario de aplicaciones
count_properties = len(properties)
# Crear el One-hot vector
total_count = count_applications + count_properties

# Crear vector para materiales
vector = []

for i in range(total_count):
    vector.append(0)