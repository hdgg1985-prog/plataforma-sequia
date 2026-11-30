"""Figura 2 (versión simplificada): diagrama de bloques de las etapas de la investigación, en una sola columna.

Uso: .venv/Scripts/python.exe scripts/articulo/figura_etapas_v2.py <carpeta_salida>
Salida: figura2_etapas_investigacion_v2.{png,tiff,pdf,svg} (600 ppp). Mismo estilo tipográfico que figs_v2.py.
La figura se arma de arriba hacia abajo (y negativa) y al final se recorta a su contenido.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
AZUL, NAR, AGUA = "#2a78d6", "#eb6834", "#1baf7a"
TXT, BORDE, GRIS, FONDO, LINEA = "#0b0b0b", "#52514e", "#8a8985", "#f4f3f0", "#c9c8c4"

W = 10.0
X0, X1 = 0.25, 9.75          # bordes de las cajas
XT, XD = 0.95, 3.55          # inicio del título y de la descripción
CX = 5.0                     # eje de las flechas
SEP = 0.40                   # espacio entre cajas (lo ocupa la flecha)

fig = plt.figure(figsize=(6.3, 7.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")


def flecha(x0, y0, x1, y1, c=BORDE):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=c, lw=0.9,
                                 shrinkA=0, shrinkB=0))


def caja(y, alto, ec=BORDE, fc=FONDO, ls="-"):
    ax.add_patch(FancyBboxPatch((X0, y), X1 - X0, alto, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=0.9, ls=ls))


def numero(y, n, color=AZUL):
    ax.add_patch(plt.Circle((X0 + 0.38, y), 0.24, fc=color, ec=color))
    ax.text(X0 + 0.38, y - 0.01, str(n), ha="center", va="center", color="white", fontsize=9, weight="bold")


def etapa(ytop, n, titulo, desc=None, alto=0.98, color=AZUL, ec=BORDE, fc=FONDO, ls="-", nota=None):
    """Dibuja una etapa cuyo borde superior está en ytop; devuelve el borde inferior."""
    y = ytop - alto
    caja(y, alto, ec=ec, fc=fc, ls=ls)
    yc = y + alto / 2
    numero(yc, n, color)
    ax.text(XT, yc + (0.12 if nota else 0), titulo, ha="left", va="center", fontsize=9, weight="bold", color=TXT,
            linespacing=1.15)
    if nota:
        ax.text(XT, yc - 0.42, nota, ha="left", va="center", fontsize=6.9, color=GRIS, style="italic")
    ax.plot([XD - 0.2, XD - 0.2], [y + 0.16, y + alto - 0.16], color=LINEA, lw=0.7)
    if desc:
        ax.text(XD, yc, desc, ha="left", va="center", fontsize=8, color=TXT, linespacing=1.3)
    return y


# ---- etapas 1 a 6, en columna
y = 0.0
textos = [
    (1, "Planteamiento", "Pronosticar el SPI-3 de PISCOp a 1 y 3 meses\nSequía: SPI-3 ≤ −1"),
    (2, "Datos y fuentes", "PISCOp, CHIRPS, NASA POWER, ERA5 y ONI (1981–2024)\n"
                           "Validación con 10 pluviómetros y el caudal de 3 ríos"),
    (3, "Predictores", "33 variables conocidas al cierre del mes de emisión\n(sin información futura)"),
]
bordes = []
for n, t, d in textos:
    ytop = y
    y = etapa(ytop, n, t, d)
    bordes.append((ytop, y))
    y -= SEP

# etapa 4: barra de tiempo proporcional a los años, con rótulos debajo de cada bloque
ytop4 = y
alto4 = 1.22
y4 = etapa(ytop4, 4, "Partición\ncronológica", alto=alto4, nota="brecha de h + 2 meses")
bordes.append((ytop4, y4))
bx0, bx1 = XD, X1 - 0.3
by, bh = y4 + alto4 - 0.48, 0.28
a0, a1 = 1981, 2025


def X(a):
    return bx0 + (a - a0) / (a1 - a0) * (bx1 - bx0)


for ini, fin, col, nombre, años in ((1981, 2009, AZUL, "Entrenamiento", "1981–2008"),
                                    (2009, 2015, NAR, "Validación", "2009–2014"),
                                    (2015, 2025, AGUA, "Prueba", "2015–2024")):
    ax.add_patch(Rectangle((X(ini), by), X(fin) - X(ini) - 0.05, bh, fc=col, ec="none"))
    xm = (X(ini) + X(fin) - 0.05) / 2
    ax.text(xm, by - 0.1, nombre, ha="center", va="top", fontsize=7.6, weight="bold", color=col)
    ax.text(xm, by - 0.38, años, ha="center", va="top", fontsize=7.2, color=TXT)
y = y4 - SEP

for n, t, d in ((5, "Entrenamiento\ny selección", "3 sistemas × 5 modelos; Optuna en 5 pliegues\n"
                                                    "Se elige con la validación (regla de parsimonia)"),
                (6, "Evaluación única", "Prueba contra el SPI-3 de PISCOp: habilidad,\n"
                                        "Diebold-Mariano con Holm, IC95 y SHAP")):
    ytop = y
    y = etapa(ytop, n, t, d)
    bordes.append((ytop, y))
    y -= SEP
for (_, abajo), (arriba, _) in zip(bordes[:-1], bordes[1:]):
    flecha(CX, abajo, CX, arriba)

# ---- decisión
hw, hh = 2.35, 0.82
yd = y - hh
ax.add_patch(Polygon([(CX - hw, yd), (CX, yd + hh), (CX + hw, yd), (CX, yd - hh)], closed=True, fc="white",
                     ec=AZUL, lw=1.1))
ax.text(CX, yd + 0.12, "¿Supera a la climatología\ny a la persistencia?", ha="center", va="center", fontsize=8,
        linespacing=1.15)
ax.text(CX, yd - 0.4, "(p de Holm < 0,05)", ha="center", va="center", fontsize=7, color=GRIS)
flecha(CX, bordes[-1][1], CX, yd + hh)

# ---- resultados (debajo de los extremos del rombo)
wr, hr = 3.0, 0.82
yr = yd - hh - 0.15 - hr
xs, xn = X1 - wr / 2, X0 + wr / 2
for xc, ec in ((xs, AGUA), (xn, NAR)):
    ax.add_patch(FancyBboxPatch((xc - wr / 2, yr), wr, hr, boxstyle="round,pad=0,rounding_size=0.12", fc="white",
                                ec=ec, lw=1.1))
ax.text(xs, yr + hr / 2, "Sí: pasa a producción", ha="center", va="center", fontsize=8.2, weight="bold")
ax.text(xn, yr + hr / 2 + 0.14, "No: pronóstico indicativo", ha="center", va="center", fontsize=8.2, weight="bold")
ax.text(xn, yr + hr / 2 - 0.17, "se conserva el modelo vigente", ha="center", va="center", fontsize=7.6)
ax.text(xn, yr - 0.08, "resultado de este estudio", ha="center", va="top", fontsize=7, color=NAR, style="italic")
flecha(CX + hw, yd, xs, yd, c=AGUA)
flecha(xs, yd, xs, yr + hr, c=AGUA)
flecha(CX - hw, yd, xn, yd, c=NAR)
flecha(xn, yd, xn, yr + hr, c=NAR)

# ---- etapa 7: en paralelo, sin flechas
y7top = yr - 0.55
y7 = etapa(y7top, 7, "En paralelo", "Terciles de ene–abr (1, 3 y 6 meses), pronóstico del caudal y\n"
                                    "plataforma que automatiza las etapas 2 a 6",
           alto=0.82, color=GRIS, ec=GRIS, fc="white", ls=(0, (3, 2)))

# ---- recorte al contenido y proporción real
ymin, ymax = y7 - 0.05, 0.05
ax.set_xlim(0, W)
ax.set_ylim(ymin, ymax)
fig.set_size_inches(6.3, 6.3 * (ymax - ymin) / W)

for ext in ("png", "tiff", "pdf", "svg"):
    kw = {"dpi": 600} if ext in ("png", "tiff") else {}
    if ext == "tiff":
        kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(OUT / f"figura2_etapas_investigacion_v2.{ext}", **kw)
print("figura2_etapas_investigacion_v2 lista")
