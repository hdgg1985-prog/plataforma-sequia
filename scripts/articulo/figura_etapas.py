"""Figura 2 del manuscrito: diagrama de bloques de las etapas de la investigación (600 ppp, PNG/TIFF/PDF/SVG).

Uso: .venv/Scripts/python.exe scripts/articulo/figura_etapas.py <carpeta_salida>
Mismo estilo que figs_v2.py (Times New Roman, paleta validada: azul = PISCOp/juez, naranja = NASA POWER, aguamarina = CHIRPS).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
AZUL, NAR, AGUA, GRIS, TXT, BORDE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985", "#0b0b0b", "#52514e"
FONDO, AZUL_C, MOR, MOR_C = "#f4f3f0", "#e3eefb", "#6b3fa0", "#efe8f7"

fig, ax = plt.subplots(figsize=(7.0, 6.1))
ax.axis("off")
ax.set_xlim(0, 14)
ax.set_ylim(0, 12.2)


def caja(x, y, w, h, num, titulo, lineas, ec=BORDE, fc=FONDO, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.18", fc=fc, ec=ec, lw=lw))
    if num:
        ax.add_patch(plt.Circle((x + 0.36, y + h - 0.36), 0.25, fc=ec, ec=ec))
        ax.text(x + 0.36, y + h - 0.37, num, ha="center", va="center", color="white", fontsize=8.5, weight="bold")
    ax.text(x + (0.72 if num else 0.2), y + h - 0.37, titulo, ha="left", va="center", fontsize=8.6, weight="bold", color=TXT)
    ax.text(x + 0.2, y + h - 0.78, "\n".join(lineas), ha="left", va="top", fontsize=7.1, color=TXT, linespacing=1.3)


def flecha(x0, y0, x1, y1, c=BORDE, estilo="-|>", ls="-", texto=None, tx=0, ty=0, ha="center"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=estilo, mutation_scale=10, color=c, lw=1.0, ls=ls,
                                 shrinkA=0, shrinkB=0))
    if texto:
        ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, texto, fontsize=6.8, color=c, ha=ha, va="center", style="italic")


# Fila superior: planteamiento, datos y validación de fuentes, tabla de modelado
caja(0.1, 9.25, 4.3, 2.75, "1", "Planteamiento",
     ["SPI-3 de PISCOp en t + h,", "con h = 1 y 3 meses", "Sequía: SPI-3 ≤ −1", "Referencias: climatología y", "persistencia"])
caja(4.85, 9.25, 4.3, 2.75, "2", "Datos y fuentes de lluvia",
     ["PISCOp, CHIRPS, NASA POWER,", "ERA5 y ONI (1981–2024)", "Validación: 10 pluviómetros y", "caudal de 3 ríos (juez", "independiente de las fuentes)"])
caja(9.6, 9.25, 4.3, 2.75, "3", "Tabla de modelado",
     ["33 predictores disponibles en t", "ONI de la estación que", "termina en t (sin fuga)", "SPI ajustado solo con el", "entrenamiento"])
flecha(4.4, 10.62, 4.85, 10.62)
flecha(9.15, 10.62, 9.6, 10.62)

# Etapa 4: partición, a lo ancho (línea de tiempo esquemática)
ax.add_patch(FancyBboxPatch((0.1, 5.95), 13.8, 2.85, boxstyle="round,pad=0.05,rounding_size=0.18", fc="white", ec=BORDE, lw=1.0))
ax.add_patch(plt.Circle((0.46, 8.45), 0.25, fc=BORDE, ec=BORDE))
ax.text(0.46, 8.44, "4", ha="center", va="center", color="white", fontsize=8.5, weight="bold")
ax.text(0.82, 8.45, "Partición cronológica 70/15/15 anclada (por fecha de emisión, con brecha de h + 2 meses)",
        ha="left", va="center", fontsize=8.6, weight="bold")
x0, x1 = 0.6, 13.4
años = (1981, 2025)


def X(a):
    return x0 + (a - años[0]) / (años[1] - años[0]) * (x1 - x0)


seg = [(1981.2, 2008.75, AZUL_C, AZUL, "Entrenamiento\n1981–2008 (63 %)"),
       (2009.0, 2014.75, "#fbeedd", NAR, "Validación\n2009–2014\n(13 %)"),
       (2015.0, 2024.95, "#ddf3ea", AGUA, "Prueba\n2015–2024 (23 %)")]
for a, b, fc, ec, t in seg:
    ax.add_patch(FancyBboxPatch((X(a), 7.15), X(b) - X(a), 0.95, boxstyle="round,pad=0.0,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text((X(a) + X(b)) / 2, 7.625, t, ha="center", va="center", fontsize=6.4 if t.count("\n") < 2 else 5.9, color=TXT,
            linespacing=1.1)
for a in (1985, 1995, 2005, 2015, 2025):
    ax.text(X(a), 6.98, str(a), ha="center", va="top", fontsize=6.6, color=GRIS)
ax.plot([X(1981), X(2025)], [7.08, 7.08], color=GRIS, lw=0.6)
ax.text(X(1981.2), 6.42, "Dentro del entrenamiento: validación cruzada de ventana expansiva con 5 pliegues y la misma brecha.",
        ha="left", va="center", fontsize=7.0, color=TXT)
ax.text(X(1981.2), 6.12, "La validación elige el modelo y lo calibra; la prueba se evalúa una sola vez.",
        ha="left", va="center", fontsize=7.0, color=TXT)
flecha(11.75, 9.25, 11.75, 8.8)

# Fila inferior: entrenamiento, evaluación, decisión y operación
caja(0.1, 2.45, 4.3, 3.05, "5", "Entrenamiento y selección",
     ["Sistemas NASA, B y D", "RF, XGBoost, SVM, apilamiento", "y votación ponderada", "Optuna TPE: 40/80/40 ensayos", "Elección en la validación con", "regla de parsimonia"], ec=AZUL)
caja(4.85, 2.45, 4.3, 3.05, "6", "Evaluación única (prueba)",
     ["Juez común: SPI-3 de PISCOp", "Habilidad aparente y real", "Diebold-Mariano (Newey-West)", "con Holm; IC95 por bloques", "Probabilidad, SHAP, deriva", "y sensibilidad"], ec=AZUL)
flecha(2.25, 5.95, 2.25, 5.5)
flecha(4.4, 3.97, 4.85, 3.97)

# Rombo de decisión
cx, cy, hw, hh = 10.75, 3.97, 1.45, 1.3
ax.add_patch(Polygon([(cx - hw, cy), (cx, cy + hh), (cx + hw, cy), (cx, cy - hh)], closed=True, fc=MOR_C, ec=MOR, lw=1.2))
for k, t in enumerate(("¿Supera a la", "climatología y a", "la persistencia?", "(Holm p < 0,05)")):
    ax.text(cx, cy + 0.42 - 0.3 * k, t, ha="center", va="center", fontsize=6.5, color=TXT)
flecha(9.15, 3.97, cx - hw, cy)
caja(12.35, 3.05, 1.55, 1.85, None, "Sí", ["Pasa a", "producción"], ec=AGUA, fc="#ddf3ea")
flecha(cx + hw, cy, 12.35, cy, c=AGUA)
caja(9.0, 0.35, 4.9, 1.75, None, "No", ["Se informa como habilidad indicativa o", "nula y se conserva el modelo vigente"], ec=NAR, fc="#fbeedd")
flecha(cx, cy - hh, cx, 2.1, c=NAR)

# Etapa 7: complementarios y plataforma
caja(0.1, 0.35, 8.4, 1.75, "7", "Análisis complementarios y plataforma",
     ["Terciles de ene–abr a 1, 3 y 6 meses (RPSS) · pronóstico del caudal en 2 ríos", "Plataforma con datos versionados, registro de modelos y monitoreo de deriva"], ec=GRIS)
flecha(7.0, 2.45, 7.0, 2.1, c=GRIS)

for ext in ("png", "tiff", "pdf", "svg"):
    kw = {"dpi": 600} if ext in ("png", "tiff") else {}
    if ext == "tiff":
        kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(OUT / f"figura2_etapas_investigacion.{ext}", **kw)
print("figura2_etapas_investigacion lista")
