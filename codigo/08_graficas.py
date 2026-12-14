"""
08_graficas.py
--------------
Paso 8: las tres gráficas de las diapositivas, con los datos reales.

  graficas/01_complejidad_modelo.png  -> subajuste, mejor grado y sobreajuste
  graficas/02_esquema_5_pliegues.png  -> cómo se reparten los 5 pliegues
  graficas/03_error_vs_grado.png      -> error de entrenamiento y de validación

Necesita los resultados de 04_kfold_5_y_10.py (ejecútalo antes).
El grado del panel del medio NO está fijado: es el que eligió K-Fold 5.
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.model_selection import KFold

import config as cfg


from config import coma, miles

X, y, grupos, tabla = cfg.cargar_datos_modelo()
resumen = pd.read_csv(cfg.RESULTADOS / "kfold5_por_grado.csv")
pliegues = pd.read_csv(cfg.RESULTADOS / "kfold5_errores_por_pliegue.csv")
mejor = cfg.mejor_grado(resumen)
print(f"Mejor grado según K-Fold 5: {mejor}")

# =================================================================
# Gráfica 1: Complejidad del modelo (grado 1, mejor grado, grado 10)
# =================================================================
paneles = [
    (1, "subajuste", cfg.TEAL_OSCURO),
    (mejor, "mejor según VC", cfg.TEAL_OSCURO),
    (10, "sobreajuste", cfg.NARANJA),
]
if mejor in (1, 10):  # caso raro: si el mejor es 1 o 10, mostramos el 3 al medio
    paneles[1] = (3, "intermedio", cfg.TEAL_OSCURO)

fig, ejes = plt.subplots(1, 3, figsize=(12, 5.8), sharey=True)
fig.subplots_adjust(top=0.81, bottom=0.36, left=0.07, right=0.98, wspace=0.12)
cfg.titulo_diapositiva(fig, "Complejidad del modelo")

x_linea = np.linspace(X.min(), X.max(), 600).reshape(-1, 1)
marcas = [50, 200, 1000, 5000]
for ax, (grado, etiqueta, color) in zip(ejes, paneles):
    modelo = cfg.crear_modelo(grado).fit(X, y)           # ajuste con todos los hogares
    ax.scatter(np.exp(X[:, 0]), np.exp(y), s=7, alpha=0.35,
               color=cfg.GRIS_PUNTOS, edgecolor="none")
    ax.plot(np.exp(x_linea[:, 0]), np.exp(modelo.predict(x_linea)),
            color=color, linewidth=2.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(marcas, [miles(m) for m in marcas])
    ax.set_yticks(marcas, [miles(m) for m in marcas])
    ax.minorticks_off()
    ax.tick_params(labelsize=9)
    ax.set_xlabel("Ingreso mensual por persona (S/)", fontsize=9)
    fila = resumen[resumen["grado"] == grado].iloc[0]
    # Número del grado y etiqueta debajo del panel (estilo diapositiva)
    ax.text(0.5, -0.33, str(grado), transform=ax.transAxes, ha="center",
            fontsize=24, fontweight="bold", color=color)
    ax.text(0.5, -0.44, etiqueta, transform=ax.transAxes, ha="center",
            fontsize=13, fontweight="bold", color=color)
    if grado == mejor:  # visto bueno (la fuente DejaVu Sans sí tiene este símbolo)
        ax.text(0.56, -0.33, "\u2713", transform=ax.transAxes, ha="left",
                fontsize=24, color=color, fontfamily="DejaVu Sans")
    ax.text(0.5, -0.55, f"MSE entrenamiento {coma(fila['mse_entrenamiento'])}  ·  "
            f"validación {coma(fila['mse_validacion'])}",
            transform=ax.transAxes, ha="center", fontsize=9, color=cfg.GRIS_EJES)
ejes[0].set_ylabel("Gasto mensual por persona (S/)")
fig.text(0.98, 0.015, "ENAHO 2025 (INEI), Puno, 1 079 hogares. Ejes en escala logarítmica. MSE en logaritmos, K-Fold 5.",
         ha="right", fontsize=8, color=cfg.GRIS_EJES)

ruta = cfg.GRAFICAS / "01_complejidad_modelo.png"
fig.savefig(ruta)
print(f"Guardada: {ruta.relative_to(cfg.RAIZ)}")
cfg.mostrar_o_cerrar(fig)

# =================================================================
# Gráfica 2: Esquema de los 5 pliegues
# =================================================================
errores = pliegues[pliegues["grado"] == mejor]["mse_validacion"].to_numpy()
k = len(errores)
cv5 = KFold(n_splits=k, shuffle=True, random_state=cfg.SEMILLA)   # el mismo del script 04
tamanos = [len(idx_val) for _, idx_val in cv5.split(X)]

fig, ax = plt.subplots(figsize=(10, 5.8))
fig.subplots_adjust(top=0.84, bottom=0.02, left=0.04, right=0.98)
cfg.titulo_diapositiva(fig, f"Validación cruzada, k = {k}")
fig.text(0.97, 0.93, f"MSE de validación del polinomio de grado {mejor}\n"
         f"ENAHO 2025 (INEI), Puno, {miles(len(y))} hogares",
         ha="right", va="center", fontsize=9.5, color=cfg.GRIS_EJES)
ax.set_xlim(0, 10)
ax.set_ylim(-1.15, k + 1.3)
ax.axis("off")

ancho, alto, x0, sep = 1.32, 0.62, 0.9, 0.08


def bloque(x, yy, color, texto=None):
    ax.add_patch(FancyBboxPatch((x, yy), ancho, alto,
                                boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=color, edgecolor="white", linewidth=2))
    if texto:
        ax.text(x + ancho / 2, yy + alto / 2, texto, ha="center", va="center",
                color="white", fontsize=13, fontweight="bold")


# Fila de encabezado: los 5 pliegues
for j in range(k):
    bloque(x0 + j * (ancho + sep), k + 0.25, cfg.TEAL_MEDIO, str(j + 1))
    ax.text(x0 + j * (ancho + sep) + ancho / 2, k + 1.05, f"{tamanos[j]} hogares",
            ha="center", fontsize=9, color=cfg.GRIS_EJES)
# Una fila por ronda: el pliegue i valida, los demás entrenan
for i in range(k):
    yy = k - 1 - i - 0.1
    for j in range(k):
        color = cfg.NARANJA_CLARO if j == i else cfg.TEAL_MEDIO
        bloque(x0 + j * (ancho + sep), yy, color)
    ax.text(x0 - 0.15, yy + alto / 2, f"Ronda {i + 1}", ha="right", va="center",
            fontsize=10, color=cfg.GRIS_EJES)
    ax.text(x0 + k * (ancho + sep) + 0.15, yy + alto / 2, coma(errores[i]),
            ha="left", va="center", fontsize=14, fontweight="bold", color=cfg.NARANJA)
# Promedio
ax.plot([x0 + k * (ancho + sep) + 0.12, x0 + k * (ancho + sep) + 1.25],
        [-0.25, -0.25], color=cfg.TEAL_OSCURO, linewidth=1.2)
ax.text(x0 + k * (ancho + sep) + 0.15, -0.62, f"CV = {coma(errores.mean())}",
        ha="left", va="center", fontsize=16, fontweight="bold", color=cfg.TEAL_OSCURO)
ax.text(x0 + k * (ancho + sep) + 0.15, -1.02, "(promedio de las 5 rondas)",
        ha="left", va="center", fontsize=8.5, color=cfg.GRIS_EJES)
# Leyenda
for xx, color, texto in [(x0, cfg.TEAL_MEDIO, "entrenamiento"),
                         (x0 + 2.6, cfg.NARANJA_CLARO, "validación")]:
    ax.add_patch(FancyBboxPatch((xx, -0.75), 0.35, 0.35, boxstyle="round,pad=0,rounding_size=0.03",
                                facecolor=color, edgecolor="none"))
    ax.text(xx + 0.48, -0.575, texto, va="center", fontsize=11, color=cfg.GRIS_EJES)

ruta = cfg.GRAFICAS / "02_esquema_5_pliegues.png"
fig.savefig(ruta)
print(f"Guardada: {ruta.relative_to(cfg.RAIZ)}")
cfg.mostrar_o_cerrar(fig)

# =================================================================
# Gráfica 3: Error de entrenamiento y de validación según el grado
# =================================================================
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(top=0.82, bottom=0.17, left=0.10, right=0.86)
cfg.titulo_diapositiva(fig, "Error y complejidad")

g = resumen["grado"].to_numpy()
ent = resumen["mse_entrenamiento"].to_numpy()
val = resumen["mse_validacion"].to_numpy()
ax.plot(g, val, color=cfg.NARANJA, linewidth=2.2, marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=1.5, zorder=3)
ax.plot(g, ent, color=cfg.TEAL_OSCURO, linewidth=2.2, marker="s", markersize=7.5,
        markeredgecolor="white", markeredgewidth=1.5, zorder=3)
ax.text(g[-1] + 0.25, val[-1], "validación\n(K-Fold 5)", color=cfg.NARANJA,
        fontsize=12, fontweight="bold", va="center")
ax.text(g[-1] + 0.25, ent[-1], "entrenamiento", color=cfg.TEAL_OSCURO,
        fontsize=12, fontweight="bold", va="center")

# Círculo en el mínimo y línea punteada hasta el eje
y_min = val[g == mejor][0]
rango = val.max() - ent.min()
ax.plot(mejor, y_min, marker="o", markersize=28, markerfacecolor="none",
        markeredgecolor=cfg.TEAL_OSCURO, markeredgewidth=2.2, zorder=4)
ax.plot([mejor, mejor], [ent.min() - 0.08 * rango, y_min], linestyle="--",
        color=cfg.TEAL_OSCURO, linewidth=1.2, zorder=1)
ax.set_xticks(g)
ax.set_xlim(0.5, 10.5)
ax.set_ylim(ent.min() - 0.08 * rango, val.max() + 0.08 * rango)
ax.set_xlabel("grado del polinomio", fontsize=12)
ax.set_ylabel("MSE (logaritmo del gasto)", fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 3)))
ax.text(mejor + 0.35, y_min - 0.06 * rango, f"mínimo: grado {mejor}\nCV = {coma(y_min)}",
        color=cfg.TEAL_OSCURO, fontsize=10, va="top")
de = resumen.loc[resumen["grado"] == mejor, "de_validacion"].item()
fig.text(0.10, 0.03, f"Ojo: las diferencias entre grados son pequeñas; la desviación "
         f"estándar entre pliegues es {coma(de)}. ENAHO 2025 (INEI), Puno.",
         fontsize=8.5, color=cfg.GRIS_EJES)

ruta = cfg.GRAFICAS / "03_error_vs_grado.png"
fig.savefig(ruta)
print(f"Guardada: {ruta.relative_to(cfg.RAIZ)}")
cfg.mostrar_o_cerrar(fig)
