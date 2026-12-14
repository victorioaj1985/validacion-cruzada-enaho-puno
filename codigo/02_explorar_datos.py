"""
02_explorar_datos.py
--------------------
Paso 2 del proceso: mirar los datos antes de modelar.

Qué hace:
  - Calcula estadísticas básicas del ingreso y del gasto por persona.
  - Dibuja la nube de puntos gasto vs. ingreso (graficas/00_dispersion.png).
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import matplotlib.pyplot as plt
import numpy as np

import config as cfg

X, y, grupos, tabla = cfg.cargar_datos_modelo()

# --- Estadísticas descriptivas ----------------------------------
variables = {
    "ingreso_pc": "Ingreso neto mensual por persona (S/)",
    "gasto_pc": "Gasto total mensual por persona (S/)",
    "MIEPERHO": "Miembros del hogar",
}
descriptivos = tabla[list(variables)].describe(percentiles=[0.25, 0.5, 0.75]).T
descriptivos.insert(0, "descripcion", [variables[v] for v in descriptivos.index])
descriptivos = descriptivos.round(2)
descriptivos.to_csv(cfg.RESULTADOS / "descriptivos.csv", encoding="utf-8")
print(descriptivos[["count", "mean", "50%", "min", "max"]].to_string())

hogares_por_grupo = tabla.groupby("CONGLOME").size()
print(f"\nHogares por conglomerado: mínimo {hogares_por_grupo.min()}, "
      f"mediana {hogares_por_grupo.median():.0f}, máximo {hogares_por_grupo.max()}")

r = np.corrcoef(X[:, 0], y)[0, 1]
print(f"Correlación entre ln(ingreso) y ln(gasto): {r:.3f}")

gastan_mas = (tabla["gasto_pc"] > tabla["ingreso_pc"]).mean()
print(f"Hogares que registran más gasto que ingreso: {100 * gastan_mas:.1f} %")
for limite in (2000, 4000):
    n = (tabla["ingreso_pc"] > limite).sum()
    print(f"Hogares con ingreso por persona mayor a S/ {limite}: {n} "
          f"({100 * n / len(tabla):.1f} %)")

# --- Gráfico de dispersión --------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.2))
fig.subplots_adjust(top=0.82, bottom=0.13, left=0.11, right=0.97)
cfg.titulo_diapositiva(fig, "¿Cuánto gasta un hogar puneño?")
ax.scatter(tabla["ingreso_pc"], tabla["gasto_pc"], s=10, alpha=0.45,
           color=cfg.GRIS_PUNTOS, edgecolor="none")
ax.set_xscale("log")
ax.set_yscale("log")
marcas = [50, 100, 200, 500, 1000, 2000, 5000]
ax.set_xticks(marcas, [cfg.miles(m) for m in marcas])
ax.set_yticks(marcas, [cfg.miles(m) for m in marcas])
ax.minorticks_off()
ax.set_xlabel("Ingreso neto mensual por persona (S/, escala logarítmica)")
ax.set_ylabel("Gasto mensual por persona (S/, escala log.)")
ax.text(0.99, 0.02, f"ENAHO 2025 (INEI), Puno: {cfg.miles(len(tabla))} hogares",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=cfg.GRIS_EJES)

ruta = cfg.GRAFICAS / "00_dispersion.png"
fig.savefig(ruta)
print(f"\nGráfica guardada en: {ruta.relative_to(cfg.RAIZ)}")
cfg.mostrar_o_cerrar(fig)
