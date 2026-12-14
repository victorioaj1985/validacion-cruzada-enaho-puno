"""
09_graficas_adicionales.py
--------------------------
Paso 9: el resto de gráficas de las diapositivas, con los datos reales.

  04_una_sola_particion.png        partición 70/30 y su error
  05_otra_particion_otro_error.png 5 particiones al azar, 5 errores distintos
  06_promedio_k_errores.png        los 5 errores de K-Fold 5 y su promedio
  07_elegir_k.png                  error estimado y costo según k (incluye k = n)
  08_agrupada_groupkfold.png       K-Fold normal vs. GroupKFold por conglomerado
  09_estabilidad_mejor_grado.png   qué grado gana con 20 semillas
  10_fuga_de_informacion.png       escalar antes de dividir vs. Pipeline
  11_flujo_completo.png            datos -> K-Fold -> elegir grado -> reajustar
  12_comparacion_metodos.png       error de validación por grado en cada método

Necesita los resultados de los scripts 03 a 07 (ejecútalos antes).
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from sklearn.model_selection import GroupKFold, KFold, train_test_split

import config as cfg
from config import coma, miles

X, y, grupos, tabla = cfg.cargar_datos_modelo()
n = len(y)
R = cfg.RESULTADOS
kf5 = pd.read_csv(R / "kfold5_por_grado.csv")
mejor = cfg.mejor_grado(kf5)
FUENTE = f"ENAHO 2025 (INEI), Puno, {miles(n)} hogares."


def guardar(fig, nombre):
    ruta = cfg.GRAFICAS / nombre
    fig.savefig(ruta)
    print(f"Guardada: {ruta.relative_to(cfg.RAIZ)}")
    cfg.mostrar_o_cerrar(fig)


def bloque(ax, x, y0, ancho, alto, color, borde="white"):
    ax.add_patch(FancyBboxPatch((x, y0), ancho, alto,
                                boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=color, edgecolor=borde, linewidth=1.2))


def lienzo(titulo, alto=5.2, ancho=10):
    fig, ax = plt.subplots(figsize=(ancho, alto))
    fig.subplots_adjust(top=0.84, bottom=0.04, left=0.03, right=0.97)
    cfg.titulo_diapositiva(fig, titulo)
    ax.axis("off")
    return fig, ax


def nota(fig, texto, x=0.035, y=0.03):
    fig.text(x, y, texto, fontsize=8.5, color=cfg.GRIS_EJES, ha="left")


# =================================================================
# 04. Una sola partición
# =================================================================
p7030 = pd.read_csv(R / "particion_70_30_por_grado.csv")
grado_7030 = cfg.mejor_grado(p7030)
mse_7030 = p7030.loc[p7030["grado"] == grado_7030, "mse_validacion"].item()
idx_ent, idx_val = train_test_split(np.arange(n), test_size=0.30, random_state=cfg.SEMILLA)

fig, ax = lienzo("Una sola partición", alto=4.4)
ax.set_xlim(0, 10)
ax.set_ylim(0, 4)
nb, x0, ancho_total = 40, 0.6, 8.8
w = ancho_total / nb
n_ent_bloques = round(nb * 0.7)
for i in range(nb):
    color = cfg.TEAL_MEDIO if i < n_ent_bloques else cfg.NARANJA_CLARO
    bloque(ax, x0 + i * w, 1.6, w, 0.62, color)
x_corte = x0 + n_ent_bloques * w
ax.text((x0 + x_corte) / 2, 1.05, f"70 %  ·  {miles(len(idx_ent))} hogares",
        ha="center", fontsize=13, fontweight="bold", color=cfg.TEAL_OSCURO)
ax.text((x_corte + x0 + ancho_total) / 2, 1.05, f"30 %  ·  {miles(len(idx_val))} hogares",
        ha="center", fontsize=13, fontweight="bold", color=cfg.NARANJA)
ax.text((x0 + x_corte) / 2, 0.55, "entrenar el modelo", ha="center", fontsize=10,
        color=cfg.GRIS_EJES)
ax.text((x_corte + x0 + ancho_total) / 2, 0.55, "medir el error", ha="center",
        fontsize=10, color=cfg.GRIS_EJES)
xm = (x_corte + x0 + ancho_total) / 2
ax.annotate("", xy=(xm, 2.32), xytext=(xm, 2.95),
            arrowprops=dict(arrowstyle="<-", color=cfg.NARANJA, lw=1.8))
ax.text(xm, 3.05, f"MSE = {coma(mse_7030)}", ha="center", fontsize=15,
        fontweight="bold", color=cfg.NARANJA)
ax.text(xm, 3.55, f"grado {grado_7030} (el mejor en esta partición)", ha="center",
        fontsize=9, color=cfg.GRIS_EJES)
nota(fig, f"Partición al azar con semilla {cfg.SEMILLA}. {FUENTE}")
guardar(fig, "04_una_sola_particion.png")

# =================================================================
# 05. Otra partición, otro error
# =================================================================
otras = pd.read_csv(R / "particion_70_30_otras_semillas.csv")
col_mse = [c for c in otras.columns if c.startswith("mse_validacion")][0]
fig, ax = lienzo("Otra partición, otro error", alto=5.0)
ax.set_xlim(0, 10)
ax.set_ylim(-0.6, 5.6)
nb, x0, w = 40, 0.25, 0.135
escala = 2.0 / otras[col_mse].max()
for fila, (_, r) in enumerate(otras.iterrows()):
    semilla = int(r["semilla"])
    _, val = train_test_split(np.arange(n), test_size=0.30, random_state=semilla)
    val = set(val)
    yy = 4.4 - fila * 1.0
    for i in range(nb):
        color = cfg.NARANJA_CLARO if i in val else cfg.TEAL_MEDIO
        bloque(ax, x0 + i * w, yy, w, 0.55, color)
    xb = x0 + nb * w + 0.25
    ax.add_patch(Rectangle((xb, yy + 0.06), r[col_mse] * escala, 0.43,
                           facecolor=cfg.NARANJA_CLARO, edgecolor="none"))
    ax.text(xb + r[col_mse] * escala + 0.08, yy + 0.275, coma(r[col_mse]),
            va="center", fontsize=12, fontweight="bold", color=cfg.GRIS_EJES)
    ax.text(9.95, yy + 0.275, f"gana grado {int(r['mejor_grado_en_esta_particion'])}",
            va="center", ha="right", fontsize=9.5, color=cfg.GRIS_EJES)
ax.text(x0, -0.35, "Cada fila: dónde cayeron los primeros 40 hogares de la base "
        "(naranja = validación).", fontsize=9, color=cfg.GRIS_EJES)
ax.text(x0 + nb * w + 0.25, 5.15, f"MSE del grado {grado_7030}", fontsize=10,
        color=cfg.GRIS_EJES)
nota(fig, f"Particiones 70/30 con semillas 1 a 5. {FUENTE}")
guardar(fig, "05_otra_particion_otro_error.png")

# =================================================================
# 06. Promedio de los k errores
# =================================================================
pliegues = pd.read_csv(R / "kfold5_errores_por_pliegue.csv")
errores = pliegues[pliegues["grado"] == mejor]["mse_validacion"].to_numpy()
fig, ax = plt.subplots(figsize=(9, 5.2))
fig.subplots_adjust(top=0.80, bottom=0.17, left=0.08, right=0.80)
cfg.titulo_diapositiva(fig, "Promedio de los k errores")
pos = np.arange(1, len(errores) + 1)
ax.bar(pos, errores, width=0.6, color=cfg.NARANJA_CLARO, edgecolor="white", zorder=2)
for p, e in zip(pos, errores):
    ax.text(p, e + 0.006, coma(e), ha="center", fontsize=11, color=cfg.GRIS_EJES)
ax.axhline(errores.mean(), color=cfg.TEAL_OSCURO, linewidth=2.2, zorder=3)
ax.text(len(errores) + 0.55, errores.mean(), f"CV = {coma(errores.mean())}",
        va="center", fontsize=16, fontweight="bold", color=cfg.TEAL_OSCURO, clip_on=False)
ax.set_xticks(pos)
ax.set_xlabel("pliegue", fontsize=11)
ax.set_ylabel("MSE de validación", fontsize=11)
ax.set_ylim(0, errores.max() * 1.18)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 2)))
nota(fig, f"K-Fold 5, polinomio de grado {mejor}. {FUENTE}", y=0.02)
guardar(fig, "06_promedio_k_errores.png")

# =================================================================
# 07. Elegir k
# =================================================================
ek = pd.read_csv(R / "elegir_k.csv")
ks = sorted(ek["k"].unique())
etiquetas = [str(k) if k != n else f"n = {miles(n)}\n(LOOCV)" for k in ks]
xpos = np.arange(len(ks))
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                               gridspec_kw={"height_ratios": [2.3, 1]})
fig.subplots_adjust(top=0.84, bottom=0.17, left=0.10, right=0.95, hspace=0.18)
cfg.titulo_diapositiva(fig, "Elegir k")
i5, i10 = ks.index(5), ks.index(10)
for ax in (ax1, ax2):
    ax.axvspan(i5 - 0.3, i10 + 0.3, color=cfg.TEAL_MEDIO, alpha=0.15, linewidth=0)
medias = []
for j, k in enumerate(ks):
    vals = ek[ek["k"] == k]["mse_cv"].to_numpy()
    medias.append(vals.mean())
    ax1.scatter(np.full(len(vals), j), vals, s=22, color=cfg.GRIS_PUNTOS, alpha=0.7,
                edgecolor="none", zorder=2)
ax1.plot(xpos, medias, color=cfg.TEAL_OSCURO, linewidth=2.2, marker="o", markersize=7,
         markeredgecolor="white", zorder=3)
ax1.set_ylabel(f"MSE estimado\n(grado {mejor})", fontsize=10)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 3)))
ax1.text(xpos[-1] + 0.25, medias[-1], "promedio", color=cfg.TEAL_OSCURO, fontsize=10,
         fontweight="bold", va="center")
ax1.text(0.2, max(ek["mse_cv"]) * 0.9995, "puntos grises: 10 semillas por k",
         fontsize=9, color=cfg.GRIS_EJES, va="top")
ax1.text((i5 + i10) / 2, ax1.get_ylim()[1], "✓", ha="center", va="bottom",
         fontsize=20, color=cfg.TEAL_OSCURO, fontfamily="DejaVu Sans")
ax2.bar(xpos, ks, width=0.55, color=cfg.NARANJA_CLARO, zorder=2)
ax2.set_yscale("log")
ax2.set_ylim(1, 5000)
for j, k in enumerate(ks):
    ax2.text(j, k * 1.4, miles(k), ha="center", fontsize=9.5, color=cfg.GRIS_EJES)
ax2.set_ylabel("ajustes\npor grado", fontsize=10)
ax2.set_yticks([])
ax2.minorticks_off()
ax2.set_xticks(xpos, etiquetas)
ax2.set_xlabel("número de pliegues (k)", fontsize=11)
nota(fig, f"Cada punto gris es una repetición de K-Fold con otra semilla. {FUENTE}", y=0.02)
guardar(fig, "07_elegir_k.png")

# =================================================================
# 08. Agrupada (GroupKFold)
# =================================================================
kf = KFold(n_splits=5, shuffle=True, random_state=cfg.SEMILLA)
gkf = GroupKFold(n_splits=5)
_, val_kf = next(iter(kf.split(X)))
_, val_gkf = next(iter(gkf.split(X, y, groups=grupos)))
en_val_kf = np.zeros(n, bool)
en_val_kf[val_kf] = True
en_val_gkf = np.zeros(n, bool)
en_val_gkf[val_gkf] = True
info = pd.DataFrame({"g": grupos, "kf": en_val_kf, "gkf": en_val_gkf})
por_g = info.groupby("g").agg(n=("kf", "size"), kf=("kf", "mean"), gkf=("gkf", "mean"))
partidos_kf = int(((por_g["kf"] > 0) & (por_g["kf"] < 1)).sum())
partidos_gkf = int(((por_g["gkf"] > 0) & (por_g["gkf"] < 1)).sum())
mezclados = por_g[(por_g["kf"] > 0) & (por_g["kf"] < 1) & (por_g["n"] >= 5)]
ejemplo = sorted(list(mezclados[mezclados["gkf"] == 1].index[:3])
                 + list(mezclados[mezclados["gkf"] == 0].index[:5]))

fig, ax = lienzo("Agrupada", alto=5.4)
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.2)
for fila, (col, titulo, ok) in enumerate([("kf", "K-Fold normal", False),
                                          ("gkf", "GroupKFold", True)]):
    yy = 3.1 - fila * 2.2
    ax.text(0.1, yy + 1.25, f"{titulo} (ronda 1)", fontsize=12, fontweight="bold",
            color=cfg.TEAL_OSCURO)
    for j, g in enumerate(ejemplo):
        xb = 0.1 + j * 0.98
        ax.add_patch(FancyBboxPatch((xb, yy), 0.86, 0.95,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor="white", edgecolor="#B5B5B5", linewidth=1.1))
        miembros = info[info["g"] == g][col].to_numpy()
        for m, v in enumerate(miembros):
            cx = xb + 0.17 + (m % 3) * 0.26
            cy = yy + 0.72 - (m // 3) * 0.24
            ax.add_patch(plt.Circle((cx, cy), 0.085, transform=ax.transData,
                                    color=cfg.NARANJA if v else cfg.TEAL_MEDIO))
    partidos = partidos_gkf if ok else partidos_kf
    color = cfg.TEAL_OSCURO if ok else cfg.NARANJA
    ax.text(7.95, yy + 0.62, f"{partidos} de {len(por_g)}", fontsize=15,
            fontweight="bold", color=color)
    ax.text(7.95, yy + 0.28, "conglomerados partidos", fontsize=9.5, color=cfg.GRIS_EJES)
    ax.text(9.85, yy + 0.45, "✓" if ok else "✗", fontsize=24, color=color,
            fontfamily="DejaVu Sans", ha="center", va="center")
ax.text(0.1, 0.12, "Cada caja es un conglomerado (viviendas vecinas); cada punto, un hogar. "
        "Naranja = validación, verde azulado = entrenamiento.", fontsize=9,
        color=cfg.GRIS_EJES)
nota(fig, f"8 conglomerados de ejemplo de los {len(por_g)}. {FUENTE}")
guardar(fig, "08_agrupada_groupkfold.png")

# =================================================================
# 09. Estabilidad del mejor grado
# =================================================================
est = pd.read_csv(R / "kfold5_estabilidad_semillas.csv")
conteo = est["mejor_grado"].value_counts().reindex(cfg.GRADOS, fill_value=0)
fig, ax = plt.subplots(figsize=(9, 5.2))
fig.subplots_adjust(top=0.80, bottom=0.14, left=0.08, right=0.97)
cfg.titulo_diapositiva(fig, "¿Qué grado gana?")
ax.bar(conteo.index, conteo.values, width=0.6, color=cfg.TEAL_MEDIO, zorder=2)
for g, v in conteo.items():
    ax.text(g, v + 0.25, str(v), ha="center", fontsize=11,
            color=cfg.GRIS_EJES if v else "#B5B5B5")
ax.set_xticks(cfg.GRADOS)
ax.set_xlabel("grado del polinomio", fontsize=11)
ax.set_ylabel(f"veces que gana (de {len(est)})", fontsize=11)
ax.set_ylim(0, conteo.max() + 2)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
nota(fig, f"K-Fold 5 repetido con {len(est)} semillas distintas. {FUENTE}", y=0.02)
guardar(fig, "09_estabilidad_mejor_grado.png")

# =================================================================
# 10. Fuga de información
# =================================================================
idx_ent1, _ = next(iter(kf.split(X)))
mu_todo, sd_todo = X[:, 0].mean(), X[:, 0].std()
mu_ent, sd_ent = X[idx_ent1, 0].mean(), X[idx_ent1, 0].std()
fig, ax = lienzo("Fuga de información", alto=5.2)
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
# Izquierda: con fuga
ax.add_patch(Rectangle((0.5, 3.0), 3.8, 0.5, facecolor="#D0D0D0", edgecolor="none"))
ax.add_patch(Rectangle((0.42, 2.92), 3.96, 0.66, fill=False, edgecolor=cfg.NARANJA,
                       linestyle="--", linewidth=1.4))
ax.text(2.4, 3.85, f"μ = {coma(mu_todo)}   σ = {coma(sd_todo)}", ha="center",
        fontsize=12, color=cfg.GRIS_EJES)
ax.text(2.4, 4.3, f"con los {miles(n)} hogares", ha="center", fontsize=9.5,
        color=cfg.GRIS_EJES)
ax.annotate("", xy=(2.4, 2.05), xytext=(2.4, 2.85),
            arrowprops=dict(arrowstyle="->", color=cfg.GRIS_EJES, lw=1.2))
ax.add_patch(Rectangle((0.5, 1.5), 3.04, 0.5, facecolor=cfg.TEAL_MEDIO, edgecolor="white"))
ax.add_patch(Rectangle((3.54, 1.5), 0.76, 0.5, facecolor=cfg.NARANJA_CLARO, edgecolor="white"))
ax.text(2.4, 0.85, "✗", ha="center", fontsize=26, color=cfg.NARANJA,
        fontfamily="DejaVu Sans")
ax.text(2.4, 0.45, "escalar antes de dividir", ha="center", fontsize=10,
        color=cfg.GRIS_EJES)
# Derecha: con Pipeline
ax.add_patch(Rectangle((5.7, 2.2), 3.04, 0.5, facecolor=cfg.TEAL_MEDIO, edgecolor="white"))
ax.add_patch(Rectangle((8.74, 2.2), 0.76, 0.5, facecolor=cfg.NARANJA_CLARO, edgecolor="white"))
ax.add_patch(Rectangle((5.62, 2.12), 3.2, 0.66, fill=False, edgecolor=cfg.TEAL_OSCURO,
                       linestyle="--", linewidth=1.4))
ax.text(7.22, 3.05, f"μ = {coma(mu_ent)}   σ = {coma(sd_ent)}", ha="center",
        fontsize=12, color=cfg.TEAL_OSCURO)
ax.text(7.22, 3.5, f"solo con los {miles(len(idx_ent1))} de entrenamiento",
        ha="center", fontsize=9.5, color=cfg.GRIS_EJES)
ax.add_patch(FancyArrowPatch((8.3, 2.85), (9.15, 2.78), connectionstyle="arc3,rad=-0.5",
                             arrowstyle="->", mutation_scale=14, color=cfg.TEAL_OSCURO,
                             lw=1.4))
ax.text(7.6, 0.85, "✓", ha="center", fontsize=26, color=cfg.TEAL_OSCURO,
        fontfamily="DejaVu Sans")
ax.text(7.6, 0.45, "Pipeline: μ y σ dentro de cada pliegue", ha="center", fontsize=10,
        color=cfg.GRIS_EJES)
nota(fig, "μ y σ del logaritmo del ingreso (ronda 1 de K-Fold 5). En este modelo el error "
     "casi no cambia (ver script 04), pero el Pipeline es la forma correcta.")
guardar(fig, "10_fuga_de_informacion.png")

# =================================================================
# 11. Flujo completo
# =================================================================
modelo_final = cfg.crear_modelo(mejor).fit(X, y)
r2 = modelo_final.score(X, y)
fig, ax = lienzo("Flujo completo", alto=4.6, ancho=11)
ax.set_xlim(0, 11)
ax.set_ylim(0, 4)
cy = 2.3
# 1. datos
ax.add_patch(Rectangle((0.3, cy - 0.2), 1.9, 0.42, facecolor="#C8C8C8", edgecolor="none"))
# 2. K-Fold
for i in range(5):
    for j in range(5):
        color = cfg.NARANJA_CLARO if i == j else cfg.TEAL_MEDIO
        ax.add_patch(Rectangle((3.05 + j * 0.34, cy + 0.55 - i * 0.27), 0.32, 0.24,
                               facecolor=color, edgecolor="white", linewidth=0.8))
# 3. elegir grado: mini curva de validación
mini = fig.add_axes([0.505, 0.36, 0.17, 0.30])
mini.plot(kf5["grado"], kf5["mse_validacion"], color=cfg.NARANJA, marker="o",
          markersize=3.5, linewidth=1.4)
ymin = kf5["mse_validacion"].min()
mini.plot(mejor, ymin, marker="o", markersize=13, markerfacecolor="none",
          markeredgecolor=cfg.TEAL_OSCURO, markeredgewidth=1.8)
mini.set_xticks([1, mejor, 10])
mini.tick_params(labelsize=7, length=2)
mini.set_yticks([])
mini.spines["left"].set_visible(False)
# 4. reajustar
ax.add_patch(Rectangle((8.65, cy - 0.2), 1.9, 0.42, facecolor=cfg.TEAL_MEDIO,
                       edgecolor="none"))
for xa, xb in [(2.35, 2.95), (4.85, 5.45), (7.95, 8.55)]:
    ax.annotate("", xy=(xb, cy), xytext=(xa, cy),
                arrowprops=dict(arrowstyle="->", color=cfg.GRIS_EJES, lw=1.2))
pasos = [(1.25, f"{miles(n)} hogares", "datos"),
         (3.9, f"K-Fold 5 × {len(cfg.GRADOS)} grados", f"{5 * len(cfg.GRADOS)} ajustes"),
         (6.6, f"elegir grado {mejor}", f"MSE = {coma(ymin)}"),
         (9.6, "reajustar con todos", f"R² = {coma(r2)}")]
for i, (xc, t1, t2) in enumerate(pasos, start=1):
    ax.add_patch(plt.Circle((xc, 0.95), 0.2, color=cfg.TEAL_OSCURO))
    ax.text(xc, 0.95, str(i), ha="center", va="center", color="white", fontsize=11,
            fontweight="bold")
    ax.text(xc, 0.42, t1, ha="center", fontsize=10.5, fontweight="bold",
            color=cfg.TEAL_OSCURO)
    ax.text(xc, 0.08, t2, ha="center", fontsize=9.5, color=cfg.GRIS_EJES)
guardar(fig, "11_flujo_completo.png")

# =================================================================
# 12. Comparación de los métodos
# =================================================================
ancha = pd.read_csv(R / "errores_validacion_por_metodo.csv")
metodos = [c for c in ancha.columns if c not in ("grado", "mse_entrenamiento_kfold5")]
nombres = {"GroupKFold 5 (conglomerados)": "GroupKFold 5", "LOOCV (k = n)": "LOOCV (k = n)"}
fig, ejes = plt.subplots(1, len(metodos), figsize=(13, 4.8), sharey=True)
fig.subplots_adjust(top=0.72, bottom=0.16, left=0.06, right=0.99, wspace=0.08)
cfg.titulo_diapositiva(fig, "Comparación de métodos")
techo = 0.30
for ax, m in zip(ejes, metodos):
    g = ancha["grado"].to_numpy()
    v = ancha[m].to_numpy()
    dentro = v <= techo
    ax.plot(g[dentro], v[dentro], color=cfg.NARANJA, marker="o", markersize=5,
            markeredgecolor="white", linewidth=1.8)
    fuera = list(zip(g[~dentro], v[~dentro]))
    for gg, vv in fuera:
        ax.annotate("", xy=(gg, techo - 0.0005), xytext=(gg, techo - 0.007),
                    arrowprops=dict(arrowstyle="->", color=cfg.NARANJA, lw=1.2))
    if fuera:
        ax.text(0.97, 0.86, "fuera de escala:\n" + "\n".join(
            f"grado {int(gg)}: {coma(vv)}" for gg, vv in fuera),
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=cfg.NARANJA)
    gmin = int(g[v.argmin()])
    ax.plot(gmin, v.min(), marker="o", markersize=14, markerfacecolor="none",
            markeredgecolor=cfg.TEAL_OSCURO, markeredgewidth=1.8)
    ax.set_title(f"{nombres.get(m, m)}\n", fontsize=11, fontweight="bold",
                 color=cfg.TEAL_OSCURO)
    ax.text(0.5, 1.02, f"mejor: grado {gmin}", transform=ax.transAxes, ha="center",
            fontsize=9.5, color=cfg.GRIS_EJES)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.set_ylim(0.225, techo)
    ax.tick_params(labelsize=8.5)
    ax.set_xlabel("grado", fontsize=9.5)
ejes[0].set_ylabel("MSE de validación", fontsize=10)
ejes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: coma(v, 2)))
nota(fig, f"Las flechas marcan valores fuera de la escala. {FUENTE}", y=0.02)
guardar(fig, "12_comparacion_metodos.png")
