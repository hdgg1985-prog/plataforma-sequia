"""Figura 2, opciones alternativas del diagrama de etapas (para elegir junto con figura_etapas_v2.py = opción A).

  Opción B: por fases, en tres columnas (Preparación → Modelado → Evaluación y decisión).
  Opción C: compacta, seis flechas en una fila con el detalle debajo y la decisión al final.

Uso: .venv/Scripts/python.exe scripts/articulo/figura_etapas_opciones.py <carpeta_salida>
Salida: figura2_etapas_opcionB.* y figura2_etapas_opcionC.* (PNG/TIFF a 600 ppp, PDF y SVG).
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
AZUL_C = "#e3eefb"


def guardar(fig, nombre):
    for ext in ("png", "tiff", "pdf", "svg"):
        kw = {"dpi": 600} if ext in ("png", "tiff") else {}
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(OUT / f"{nombre}.{ext}", **kw)
    plt.close(fig)
    print(nombre, "lista")


def flecha(ax, x0, y0, x1, y1, c=BORDE, lw=0.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=c, lw=lw,
                                 shrinkA=0, shrinkB=0))


def rcaja(ax, x, y, w, h, ec=BORDE, fc=FONDO, ls="-", lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fc, ec=ec, lw=lw, ls=ls))


def circulo(ax, x, y, n, color=AZUL, r=0.2, fs=8.5):
    ax.add_patch(plt.Circle((x, y), r, fc=color, ec=color))
    ax.text(x, y - 0.01, str(n), ha="center", va="center", color="white", fontsize=fs, weight="bold")


# =============================================================== OPCIÓN B: por fases
def opcion_b():
    W, H = 10.0, 8.4
    fig = plt.figure(figsize=(6.6, 6.6 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    cw, gap = 3.0, 0.45
    xs = [0.1, 0.1 + cw + gap, 0.1 + 2 * (cw + gap)]
    ytop = H - 0.1
    hh = 0.55
    fases = ("A. Preparación", "B. Modelado", "C. Evaluación y decisión")
    for x, f in zip(xs, fases):
        ax.add_patch(Rectangle((x, ytop - hh), cw, hh, fc=AZUL, ec="none"))
        ax.text(x + cw / 2, ytop - hh / 2, f, ha="center", va="center", color="white", fontsize=9, weight="bold")
    for k in range(2):
        flecha(ax, xs[k] + cw + 0.04, ytop - hh / 2, xs[k + 1] - 0.04, ytop - hh / 2, lw=1.1)

    def etapa(x, ysup, alto, n, titulo, lineas, color=AZUL):
        y = ysup - alto
        rcaja(ax, x, y, cw, alto)
        circulo(ax, x + 0.32, ysup - 0.32, n, color)
        ax.text(x + 0.62, ysup - 0.32, titulo, ha="left", va="center", fontsize=8.6, weight="bold")
        if lineas:
            ax.text(x + 0.2, ysup - 0.66, "\n".join(lineas), ha="left", va="top", fontsize=7.5, linespacing=1.3)
        return y

    y0 = ytop - hh - 0.3
    sep = 0.32
    # columna A
    a1 = etapa(xs[0], y0, 1.28, 1, "Planteamiento", ["SPI-3 de PISCOp a 1 y 3 meses", "Sequía: SPI-3 ≤ −1"])
    a2 = etapa(xs[0], a1 - sep, 1.52, 2, "Datos y fuentes",
               ["PISCOp, CHIRPS, NASA POWER,", "ERA5 y ONI (1981–2024)", "Validación: pluviómetros y caudal"])
    a3 = etapa(xs[0], a2 - sep, 1.28, 3, "Predictores", ["33 variables conocidas en t", "(sin información futura)"])
    for (s, i) in ((a1, a1 - sep), (a2, a2 - sep)):
        flecha(ax, xs[0] + cw / 2, s, xs[0] + cw / 2, i)
    # columna B
    b4 = etapa(xs[1], y0, 2.1, 4, "Partición cronológica", None)
    for k, (col, nom, años) in enumerate(((AZUL, "Entrenamiento", "1981–2008"), (NAR, "Validación", "2009–2014"),
                                          (AGUA, "Prueba", "2015–2024"))):
        yy = y0 - 0.8 - 0.36 * k
        ax.add_patch(Rectangle((xs[1] + 0.22, yy - 0.11), 0.34, 0.22, fc=col, ec="none"))
        ax.text(xs[1] + 0.66, yy, nom, ha="left", va="center", fontsize=7.4, weight="bold", color=col)
        ax.text(xs[1] + cw - 0.15, yy, años, ha="right", va="center", fontsize=7.4)
    ax.text(xs[1] + 0.22, b4 + 0.2, "brecha de h + 2 meses", ha="left", va="center", fontsize=7,
            color=GRIS, style="italic")
    b5 = etapa(xs[1], b4 - sep, 1.98, 5, "Entrenamiento y selección",
               ["3 sistemas: NASA, B y D", "5 modelos: RF, XGBoost, SVM,", "apilamiento y votación",
                "Elección en la validación"])
    flecha(ax, xs[1] + cw / 2, b4, xs[1] + cw / 2, b4 - sep)
    # columna C
    c6 = etapa(xs[2], y0, 1.5, 6, "Evaluación única",
               ["Prueba contra el SPI-3 de PISCOp", "Diebold-Mariano con Holm,", "IC95 y SHAP"])
    cx, hw, dh = xs[2] + cw / 2, 1.42, 0.72
    yd = c6 - 0.3 - dh
    ax.add_patch(Polygon([(cx - hw, yd), (cx, yd + dh), (cx + hw, yd), (cx, yd - dh)], closed=True, fc="white",
                         ec=AZUL, lw=1.1))
    ax.text(cx, yd + 0.1, "¿Supera a la climatología\ny a la persistencia?", ha="center", va="center",
            fontsize=7.4, linespacing=1.12)
    ax.text(cx, yd - 0.36, "(p de Holm < 0,05)", ha="center", va="center", fontsize=6.6, color=GRIS)
    flecha(ax, cx, c6, cx, yd + dh)
    wr, hr = 1.42, 0.78
    yr = yd - dh - 0.35 - hr
    for xc, ec, t1, t2 in ((xs[2] + wr / 2, NAR, "No: indicativo", "modelo vigente"),
                           (xs[2] + cw - wr / 2, AGUA, "Sí: producción", None)):
        rcaja(ax, xc - wr / 2, yr, wr, hr, ec=ec, fc="white", lw=1.1)
        ax.text(xc, yr + hr / 2 + (0.13 if t2 else 0), t1, ha="center", va="center", fontsize=7.6, weight="bold")
        if t2:
            ax.text(xc, yr + hr / 2 - 0.17, t2, ha="center", va="center", fontsize=7)
    ax.text(xs[2] + wr / 2, yr - 0.08, "este estudio", ha="center", va="top", fontsize=6.8, color=NAR,
            style="italic")
    off = cx - (xs[2] + wr / 2)                 # distancia horizontal del centro de cada caja al eje
    y_borde = yd - dh * (1 - off / hw)          # punto del borde inferior del rombo sobre cada caja
    flecha(ax, cx - off, y_borde, cx - off, yr + hr, c=NAR)
    flecha(ax, cx + off, y_borde, cx + off, yr + hr, c=AGUA)
    # etapa 7 a lo ancho
    y7 = min(a3, b5, yr - 0.3) - 0.35 - 0.62
    rcaja(ax, 0.1, y7, W - 0.2, 0.62, ec=GRIS, fc="white", ls=(0, (3, 2)))
    circulo(ax, 0.42, y7 + 0.31, 7, GRIS)
    ax.text(0.72, y7 + 0.31, "En paralelo:", ha="left", va="center", fontsize=8.6, weight="bold")
    ax.text(2.02, y7 + 0.31, "terciles de ene–abr (1, 3 y 6 meses), pronóstico del caudal y plataforma que "
                             "automatiza las etapas 2 a 6", ha="left", va="center", fontsize=7.6)
    ax.set_ylim(y7 - 0.06, H)
    fig.set_size_inches(6.6, 6.6 * (H - y7 + 0.06) / W)
    guardar(fig, "figura2_etapas_opcionB")


# =============================================================== OPCIÓN C: compacta en una fila
def opcion_c():
    W, H = 10.0, 5.1
    fig = plt.figure(figsize=(6.7, 6.7 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    w, d, hc, paso = 1.62, 0.26, 1.0, 1.645
    ytop = H - 0.1
    yc = ytop - hc
    titulos = ["Planteamiento", "Datos y\nfuentes", "Predictores", "Partición\ncronológica", "Entrenamiento\ny selección",
               "Evaluación\núnica"]
    detalles = [
        ["SPI-3 de PISCOp", "a 1 y 3 meses", "Sequía: SPI-3 ≤ −1"],
        ["PISCOp, CHIRPS,", "NASA POWER, ERA5", "y ONI (1981–2024)", "Validación: pluviómetros", "y caudal"],
        ["33 variables", "conocidas en t", "(sin información", "futura)"],
        None,
        ["3 sistemas × 5", "modelos; Optuna", "en 5 pliegues", "Elección en la", "validación"],
        ["Una sola vez contra", "el SPI-3 de PISCOp", "Diebold-Mariano", "con Holm, IC95", "y SHAP"],
    ]
    tonos = ["#1f5fae", "#2468c0", "#2a78d6", "#3a86de", "#4b93e3", "#5ca0e8"]
    for k in range(6):
        x = 0.05 + k * paso
        pts = [(x, yc), (x + w - d, yc), (x + w, yc + hc / 2), (x + w - d, yc + hc), (x, yc + hc)]
        if k > 0:
            pts.append((x + d, yc + hc / 2))
        ax.add_patch(Polygon(pts, closed=True, fc=tonos[k], ec="white", lw=1.0))
        xm = x + w / 2 + (d / 4 if k > 0 else -d / 4)
        ax.text(xm, yc + hc - 0.24, str(k + 1), ha="center", va="center", color="white", fontsize=9.5, weight="bold")
        ax.text(xm, yc + 0.36, titulos[k], ha="center", va="center", color="white", fontsize=7.2, weight="bold",
                linespacing=1.05)
        xd = x + w / 2
        if detalles[k]:
            ax.text(xd, yc - 0.14, "\n".join(detalles[k]), ha="center", va="top", fontsize=6.6, linespacing=1.28)
    # detalle de la etapa 4 con colores
    xd = 0.05 + 3 * paso + w / 2
    for j, (col, t) in enumerate(((AZUL, "Entrenamiento"), (None, "1981–2008"), (NAR, "Validación"),
                                  (None, "2009–2014"), (AGUA, "Prueba"), (None, "2015–2024"))):
        ax.text(xd, yc - 0.14 - 0.215 * j, t, ha="center", va="top", fontsize=6.6,
                color=col or TXT, weight="bold" if col else "normal")
    ax.text(xd, yc - 0.14 - 0.215 * 6 - 0.02, "brecha h + 2 meses", ha="center", va="top", fontsize=6.2, color=GRIS,
            style="italic")
    # decisión debajo de la etapa 6
    cx, hw, dh = 8.55, 1.38, 0.66
    yd = 1.3
    x6 = 0.05 + 5 * paso
    flecha(ax, cx, yc - 1.12, cx, yd + dh, c=BORDE)  # nace debajo del detalle de la etapa 6
    ax.add_patch(Polygon([(cx - hw, yd), (cx, yd + dh), (cx + hw, yd), (cx, yd - dh)], closed=True, fc="white",
                         ec=AZUL, lw=1.1))
    ax.text(cx, yd + 0.09, "¿Supera a la climatología\ny a la persistencia?", ha="center", va="center",
            fontsize=7, linespacing=1.1)
    ax.text(cx, yd - 0.33, "(p de Holm < 0,05)", ha="center", va="center", fontsize=6.3, color=GRIS)
    # resultados: No a la izquierda del rombo, Sí debajo-derecha
    wr, hr = 2.15, 0.72
    xn = cx - hw - 0.35 - wr
    rcaja(ax, xn, yd - hr / 2, wr, hr, ec=NAR, fc="white", lw=1.1)
    ax.text(xn + wr / 2, yd + 0.12, "No: pronóstico indicativo", ha="center", va="center", fontsize=7.2,
            weight="bold")
    ax.text(xn + wr / 2, yd - 0.16, "se conserva el modelo vigente", ha="center", va="center", fontsize=6.7)
    ax.text(xn + wr / 2, yd - hr / 2 - 0.06, "resultado de este estudio", ha="center", va="top", fontsize=6.4,
            color=NAR, style="italic")
    flecha(ax, cx - hw, yd, xn + wr, yd, c=NAR)
    ws = 1.9
    ys_ = yd - dh - 0.2 - 0.5
    rcaja(ax, cx - ws / 2, ys_, ws, 0.5, ec=AGUA, fc="white", lw=1.1)
    ax.text(cx, ys_ + 0.25, "Sí: pasa a producción", ha="center", va="center", fontsize=7.2, weight="bold")
    flecha(ax, cx, yd - dh, cx, ys_ + 0.5, c=AGUA)
    # etapa 7
    rcaja(ax, 0.05, 0.08, xn - 0.4, 1.0, ec=GRIS, fc="white", ls=(0, (3, 2)))
    circulo(ax, 0.38, 0.58, 7, GRIS)
    ax.text(0.68, 0.58, "En paralelo: terciles de ene–abr (1, 3 y 6 meses),\npronóstico del caudal y plataforma\n"
                        "que automatiza las etapas 2 a 6", ha="left", va="center", fontsize=6.9, linespacing=1.3)
    yb = min(ys_, 0.08) - 0.08
    ax.set_ylim(yb, H)
    fig.set_size_inches(6.7, 6.7 * (H - yb) / W)
    guardar(fig, "figura2_etapas_opcionC")


opcion_b()
opcion_c()
