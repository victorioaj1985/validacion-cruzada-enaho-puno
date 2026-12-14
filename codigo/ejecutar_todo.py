"""
ejecutar_todo.py
----------------
Ejecuta todos los pasos del proyecto, en orden, con un solo clic.
En Positron: abre este archivo y pulsa el botón "Run" (triángulo) arriba a la derecha.
"""

import runpy
import time
from pathlib import Path

try:
    CARPETA = Path(__file__).resolve().parent
except NameError:
    CARPETA = Path.cwd() / "codigo"

PASOS = [
    "01_preparar_datos.py",
    "02_explorar_datos.py",
    "03_particion_70_30.py",
    "04_kfold_5_y_10.py",
    "05_groupkfold.py",
    "06_elegir_k_y_loocv.py",
    "07_comparar_y_modelo_final.py",
    "08_graficas.py",
    "09_graficas_adicionales.py",
]

inicio = time.time()
for paso in PASOS:
    print("\n" + "=" * 70)
    print(f"  {paso}")
    print("=" * 70)
    runpy.run_path(str(CARPETA / paso), run_name="__main__")

print(f"\nListo. Todo tardó {time.time() - inicio:.0f} segundos.")
print("Revisa las carpetas graficas/ y resultados/.")
