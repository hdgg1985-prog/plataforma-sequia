"""Orquestación del protocolo completo.

Orden (cada etapa usa solo los datos que le corresponden):
 1. Partición cronológica 70/15/15 con purga                     → entrenamiento | validación | prueba
 2. Pliegues de ventana expansiva dentro del entrenamiento
 3. Búsqueda TPE de cada modelo base (solo entrenamiento)
 4. Cuadrícula de los híbridos en los mismos pliegues
 5. Reentrenamiento con la configuración óptima en el entrenamiento → evaluación en VALIDACIÓN
 6. Selección del modelo (validación + parsimonia, por defecto) y calibración (σ, cuantiles conformales)
 7. Reentrenamiento con entrenamiento + validación → evaluación ÚNICA en la PRUEBA
 8. Inferencia robusta (bootstrap por bloques, Diebold-Mariano, Holm), estabilidad, SHAP, deriva y sensibilidad
 9. Registro de configuración, versiones, huellas y modelos
"""
from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import estadistica as E
from . import metricas as M
from .espacios import BASES, ETIQUETAS, FIJOS, HIBRIDOS, INTERPRETABILIDAD, OPTUNA, SEMILLA, espacios_por_defecto
from .explicabilidad import estabilidad_kendall, importancia_global, valores_shap
from .optimizacion import cv_base, optimizar_base, optimizar_hibridos, reentrenar, rmse
from .particion import ConfigParticion, particion_temporal
from .registro import guardar_json, guardar_modelo, nueva_carpeta, sha256_df, versiones
from .validacion import ConfigCV, VentanaExpansiva


@dataclass
class ConfigProtocolo:
    col_fecha: str = "date"
    col_fecha_objetivo: str = "target_date"
    col_grupo: str | None = "station_code"
    col_objetivo: str = "y_spi3"
    predictores: list[str] = field(default_factory=list)
    referencias: dict[str, str] = field(default_factory=lambda: {"persistencia_operativa": "persistencia_operativa",
                                                                  "persistencia_objetivo": "persistencia_objetivo",
                                                                  "persistencia_piscop": "persistencia_piscop"})
    referencia_operativa: str = "persistencia_operativa"   # la que exige la regla de adopción
    # Juez independiente (habilidad REAL): si la tabla trae esta columna, la prueba también se califica contra ella y la
    # regla de adopción usa esa calificación. Para el sistema D coincide con el objetivo.
    col_juez: str | None = "y_juez"
    referencias_juez: dict[str, str] = field(default_factory=lambda: {"persistencia_operativa": "persistencia_operativa",
                                                                       "persistencia_juez": "persistencia_juez"})
    umbral_sequia: float = -1.0
    particion: ConfigParticion = field(default_factory=ConfigParticion)
    cv: ConfigCV = field(default_factory=ConfigCV)
    modelos: list[str] = field(default_factory=lambda: BASES + HIBRIDOS)
    espacios: dict = field(default_factory=espacios_por_defecto)
    ensayos: dict = field(default_factory=lambda: dict(OPTUNA["ensayos"]))
    cfg_optuna: dict = field(default_factory=dict)
    semilla: int = SEMILLA
    seleccion: str = "validacion_parsimonia"   # | "multicriterio" | "cv"
    reentrenar_con_validacion: bool = True
    n_internos_hibridos: int = 3
    stacking_positivo: bool = True
    n_bootstrap: int = 1000
    bloque_bootstrap: int = 12
    shap: bool = True
    n_shap: int = 400
    sensibilidad_ruido: float = 0.20
    sensibilidad_sin: dict = field(default_factory=lambda: {"ONI": ["oni", "oni_lag1", "oni_lag3", "oni_delta3"]})
    sensibilidad_loso: bool = False
    semillas_extra: list[int] = field(default_factory=list)
    carpeta_resultados: str = "resultados"
    etiqueta: str = "corrida"
    carpeta_fija: str | None = None          # la plataforma fija la carpeta de cada ejecución (artifacts/protocolo/<run_id>)

    def a_dict(self) -> dict:
        d = asdict(self)
        return d


def _preparar(df: pd.DataFrame, c: ConfigProtocolo) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d[c.col_fecha])
    if c.col_fecha_objetivo in d:
        d["target_date"] = pd.to_datetime(d[c.col_fecha_objetivo])
    else:
        d["target_date"] = d["date"] + pd.DateOffset(months=c.particion.horizonte)
    d["y_spi3"] = pd.to_numeric(d[c.col_objetivo], errors="coerce")
    d["_grupo"] = d[c.col_grupo].astype(str) if c.col_grupo and c.col_grupo in d else "todos"
    faltan = [p for p in c.predictores if p not in d]
    if faltan:
        raise ValueError(f"Predictores ausentes: {faltan}")
    d = d.dropna(subset=["y_spi3"])
    d = d.sort_values(["date", "_grupo"]).reset_index(drop=True)
    return d


def _seleccionar(c, nombres, cv_tab, val_met, val_pred, vdf, costos):
    filas = []
    for n in nombres:
        filas.append({"modelo": n, "rmse_cv": cv_tab[n].mean(), "de_cv": cv_tab[n].std(ddof=1),
                      "rmse_validacion": val_met[n]["rmse"], "mae_validacion": val_met[n]["mae"],
                      "rmse_entrenamiento": val_met[n].get("rmse_entrenamiento", np.nan),
                      "interpretabilidad": INTERPRETABILIDAD.get(n, 0.5), "costo_s": costos.get(n, np.nan)})
    t = pd.DataFrame(filas).set_index("modelo")
    notas = []
    if c.seleccion == "cv":
        ganador = t["rmse_cv"].idxmin()
    elif c.seleccion == "multicriterio":
        def norm(v, mayor_mejor=False):
            v = v.astype(float)
            if np.isclose(v.max(), v.min()):
                return pd.Series(1.0, index=v.index)
            z = (v - v.min()) / (v.max() - v.min())
            return z if mayor_mejor else 1 - z
        brecha = (t["rmse_cv"] - t.get("rmse_entrenamiento", t["rmse_cv"])).abs()
        t["puntaje"] = (0.40 * norm(t["rmse_cv"]) + 0.15 * norm(t["mae_validacion"]) + 0.15 * norm(t["de_cv"])
                        + 0.10 * norm(brecha) + 0.10 * t["interpretabilidad"] + 0.10 * norm(t["costo_s"]))
        ganador = t["puntaje"].idxmax()
    else:
        mejor = t["rmse_validacion"].idxmin()
        perd = {n: E.perdida_por_fecha(vdf.assign(_p=val_pred[n]), "_p") for n in nombres}
        no_dif = [mejor]
        for n in nombres:
            if n == mejor:
                continue
            dm = E.diebold_mariano(perd[n], perd[mejor], c.particion.horizonte)
            t.loc[n, "p_dm_vs_mejor"] = dm["p"]
            if np.isfinite(dm["p"]) and dm["p"] >= 0.05:
                no_dif.append(n)
        ganador = max(no_dif, key=lambda n: (INTERPRETABILIDAD.get(n, 0.5), -t.loc[n, "rmse_validacion"]))
        if ganador != mejor:
            notas.append(f"{ETIQUETAS.get(ganador, ganador)} no difiere significativamente de "
                         f"{ETIQUETAS.get(mejor, mejor)} en la validación (Diebold-Mariano p ≥ 0,05) y es más "
                         f"interpretable: se aplica la regla de parsimonia.")
    return ganador, t.reset_index(), notas


def _evaluar_juez(c: ConfigProtocolo, prd: pd.DataFrame, nombres: list[str], calib: dict, tr_df: pd.DataFrame,
                  h: int, ganador: str) -> dict:
    """Califica las predicciones de prueba contra el juez (p. ej., SPI-3 de PISCOp): métricas, IC95 por bootstrap de
    bloques, Diebold-Mariano con Newey-West y Holm frente a las referencias, y regla de adopción.
    El modelo ya está elegido y calibrado con su propio objetivo: aquí solo se mide, no se ajusta nada."""
    cj = c.col_juez
    d = prd.dropna(subset=[cj]).reset_index(drop=True)
    d = d.assign(y_spi3=d[cj])                  # las funciones de métricas leen la columna y_spi3
    p_ref = M.frecuencia_climatologica(tr_df.dropna(subset=[cj]), d, "_grupo", col_obj=cj, umbral=c.umbral_sequia)
    met = {}
    for m in nombres:
        met[m] = M.evaluar_completo(d.assign(_p=d[f"pred_{m}"]), "_p", calib[m]["sigma"], p_ref, c.referencias_juez,
                                    c.umbral_sequia, {"80": calib[m]["q80"], "95": calib[m]["q95"]})
    refs = {"climatologia": np.zeros(len(d))}
    for nom, col in c.referencias_juez.items():
        if col in d:
            refs[nom] = d[col].to_numpy(float)
    for nom, v in refs.items():
        dd = d.assign(_p=v).dropna(subset=["_p"])
        met[nom] = M.regresion(dd["y_spi3"], dd["_p"])
        met[nom]["ss_climatologia"] = M.habilidad(dd["y_spi3"], dd["_p"], np.zeros(len(dd)))
    d = d.assign(**{f"_ref_{k}": v for k, v in refs.items()})
    perd = {m: E.perdida_por_fecha(d, f"pred_{m}") for m in nombres}
    perd_ref = {k: E.perdida_por_fecha(d.dropna(subset=[f"_ref_{k}"]), f"_ref_{k}") for k in refs}
    filas = []
    for ref in refs:
        pv = {}
        bloque = []
        for m in nombres:
            r = E.diebold_mariano(perd[m], perd_ref[ref], h)
            pv[m] = r["p"]
            bloque.append({"familia": f"frente a {ref} (juez)", "a": m, "b": ref, **r})
        adj = E.holm(pv)
        for row in bloque:
            row["p_holm"] = adj.get(row["a"], np.nan)
        filas += bloque
    # referencias entre sí (persistencias frente a la climatología), como en la Tabla 1 del manuscrito
    pv = {k: E.diebold_mariano(perd_ref[k], perd_ref["climatologia"], h)["p"] for k in refs if k != "climatologia"}
    adj = E.holm(pv)
    for k in pv:
        r = E.diebold_mariano(perd_ref[k], perd_ref["climatologia"], h)
        filas.append({"familia": "referencias frente a climatologia (juez)", "a": k, "b": "climatologia", **r,
                      "p_holm": adj.get(k, np.nan)})
    dm = pd.DataFrame(filas)
    for m in nombres:
        col = f"pred_{m}"
        met[m]["ss_ic95"] = E.bootstrap_bloques(d, lambda x, col=col: M.habilidad(x["y_spi3"], x[col], np.zeros(len(x))),
                                                c.n_bootstrap, c.bloque_bootstrap, semilla=c.semilla)
        met[m]["rmse_ic95"] = E.bootstrap_bloques(d, lambda x, col=col: rmse(x["y_spi3"], x[col]), c.n_bootstrap,
                                                  c.bloque_bootstrap, semilla=c.semilla)

    def p_holm(a, b):
        x = dm[(dm["a"] == a) & (dm["b"] == b) & dm["familia"].str.startswith("frente a")]
        return float(x["p_holm"].iloc[0]) if len(x) else np.nan

    adop = {}
    ro = c.referencia_operativa
    for m in nombres:
        ok_c = met[m]["ss_climatologia"] > 0 and p_holm(m, "climatologia") < 0.05
        ok_p = (ro not in refs) or (met[m].get(f"ss_{ro}", -1) > 0 and p_holm(m, ro) < 0.05)
        adop[m] = {"supera_climatologia": bool(ok_c), "supera_persistencia_operativa": bool(ok_p),
                   "cumple_regla": bool(ok_c and ok_p)}
    return {"metricas": met, "dm": dm, "adopcion": adop, "n": int(len(d))}


def ejecutar(df: pd.DataFrame, c: ConfigProtocolo, progreso=None) -> dict:
    t_inicio = time.perf_counter()
    avisar = progreso or (lambda f, m: None)
    d = _preparar(df, c)
    h, emb = c.particion.horizonte, c.particion.embargo
    c.cv.horizonte, c.cv.embargo = h, emb
    preds = list(c.predictores)
    huella = sha256_df(d[["date", "target_date", "_grupo", "y_spi3"] + preds])
    if c.carpeta_fija:
        out_dir = Path(c.carpeta_fija)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = nueva_carpeta(c.carpeta_resultados, c.etiqueta, huella)
    avisar(0.01, "Partición cronológica")
    part = particion_temporal(d, c.particion)
    tr_df, va_df, pr_df = (d.iloc[i].reset_index(drop=True) for i in (part.entrenamiento, part.validacion,
                                                                       part.prueba))
    if min(len(tr_df), len(va_df), len(pr_df)) == 0:
        raise ValueError("Algún subconjunto quedó vacío: revise la partición")

    def arr(x):
        return (x[preds], x["y_spi3"].to_numpy(float), x["date"].to_numpy(), x["target_date"].to_numpy())

    Xtr, ytr, ftr, fotr = arr(tr_df)
    cv = VentanaExpansiva(ftr, fotr, c.cv)
    pliegues = cv.pliegues_
    bases_sel = [m for m in BASES if m in c.modelos]
    hib_sel = [m for m in HIBRIDOS if m in c.modelos]
    if hib_sel and len(bases_sel) < 2:
        raise ValueError("Los híbridos necesitan al menos dos modelos base")
    res: dict = {"modelos": {}}
    oof = {}
    cv_tab = {}
    costos = {}
    # ---------------------------------------------------------------- 3. búsqueda de las bases
    for i, m in enumerate(bases_sel):
        avisar(0.03 + 0.45 * i / max(1, len(bases_sel)), f"Optimizando {ETIQUETAS[m]}")
        n_e = int(c.ensayos.get(m, OPTUNA["ensayos"].get(m, 30)))
        t0 = time.perf_counter()
        r = optimizar_base(m, c.espacios[m], Xtr, ytr, ftr, fotr, pliegues, n_e, c.semilla, h, emb, c.cfg_optuna,
                           progreso=lambda k, n, nom: avisar(0.03 + 0.45 * (i + k / n) / max(1, len(bases_sel)),
                                                             f"{ETIQUETAS[nom]}: ensayo {k}/{n}"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            punt, o, ent = cv_base(m, r["mejores_params"], Xtr, ytr, ftr, fotr, pliegues, c.semilla, h, emb)
        costos[m] = (time.perf_counter() - t0) / max(1, r["n_ensayos"])
        oof[m], cv_tab[m] = o, punt
        r["ensayos"].to_csv(out_dir / f"optuna_{m}.csv", index=False)
        res["modelos"][m] = {"mejores_params": r["mejores_params"], "rmse_cv_pliegues": punt,
                             "rmse_entrenamiento_pliegues": ent, "busqueda": {k: v for k, v in r.items()
                                                                               if k not in ("ensayos",)}}
    params_bases = {m: res["modelos"][m]["mejores_params"] for m in bases_sel}
    # ---------------------------------------------------------------- 4. híbridos
    if hib_sel:
        avisar(0.50, "Ajustando los híbridos en los mismos pliegues")
        t0 = time.perf_counter()
        rh = optimizar_hibridos(params_bases, {k: c.espacios[k] for k in hib_sel}, Xtr, ytr, ftr, fotr, pliegues,
                                oof, c.semilla, h, emb, c.n_internos_hibridos, c.stacking_positivo)
        for m in hib_sel:
            oof[m], cv_tab[m] = rh[m]["oof"], rh[m]["rmse_pliegues"]
            rh[m]["rejilla"].drop(columns=["rmse_pliegues"]).to_csv(out_dir / f"rejilla_{m}.csv", index=False)
            costos[m] = sum(costos.get(b, 0) for b in bases_sel) * (c.n_internos_hibridos + 1) + \
                (time.perf_counter() - t0) / len(hib_sel)
            res["modelos"][m] = {"mejores_params": {rh[m]["nombre_param"]: rh[m]["mejor_param"]},
                                 "rmse_cv_pliegues": rh[m]["rmse_pliegues"]}
    nombres = bases_sel + hib_sel
    cv_df = pd.DataFrame(cv_tab, index=[f"pliegue_{k + 1}" for k in range(len(pliegues))])
    cv_df.to_csv(out_dir / "cv_rmse_pliegues.csv")
    res["friedman_cv"] = E.friedman(cv_df)
    oof_df = tr_df[["date", "target_date", "_grupo", "y_spi3"]].assign(**{f"oof_{m}": oof[m] for m in nombres})
    oof_df.to_csv(out_dir / "predicciones_oof.csv", index=False)
    # ---------------------------------------------------------------- 5. validación
    avisar(0.60, "Reentrenando con el entrenamiento y evaluando en la validación")
    Xva, yva, fva, fova = arr(va_df)
    modelos_tr, val_pred, val_met = {}, {}, {}
    p_ref_va = M.frecuencia_climatologica(tr_df, va_df, "_grupo", umbral=c.umbral_sequia)
    for m in nombres:
        par = res["modelos"][m]["mejores_params"]
        par = par.get("alpha", par.get("p")) if m in HIBRIDOS else par
        mod = reentrenar(m, par, Xtr, ytr, ftr, fotr, c.semilla, h, emb, params_bases, c.n_internos_hibridos,
                         c.stacking_positivo, final=True)
        modelos_tr[m] = mod
        val_pred[m] = mod.predict(Xva)
        s = M.sigma_residuos(val_pred[m] - yva)
        val_met[m] = M.evaluar_completo(va_df.assign(_p=val_pred[m]), "_p", s, p_ref_va, c.referencias,
                                        c.umbral_sequia)
        val_met[m]["rmse_entrenamiento"] = rmse(ytr, mod.predict(Xtr))
        val_met[m]["sigma"] = s
        res["modelos"][m]["n_arboles"] = getattr(mod, "n_arboles_", None)
        if hasattr(mod, "convergio_"):
            res["modelos"][m]["svr_convergio"] = bool(mod.convergio_)
        if hasattr(mod, "pesos_"):
            res["modelos"][m]["pesos"] = mod.pesos_
    pd.DataFrame(val_met).T.to_csv(out_dir / "metricas_validacion.csv")
    va_df.assign(**{f"pred_{m}": val_pred[m] for m in nombres}).to_csv(out_dir / "predicciones_validacion.csv",
                                                                       index=False)
    # ---------------------------------------------------------------- 6. selección y calibración
    ganador, tab_sel, notas = _seleccionar(c, nombres, cv_df, val_met, val_pred, va_df, costos)
    tab_sel.to_csv(out_dir / "seleccion.csv", index=False)
    calib = {}
    for m in nombres:
        r = val_pred[m] - yva
        calib[m] = {"sigma": M.sigma_residuos(r), "q80": M.cuantil_conformal(np.abs(r), 0.80),
                    "q95": M.cuantil_conformal(np.abs(r), 0.95)}
    res.update({"ganador": ganador, "notas_seleccion": notas, "calibracion": calib,
                "criterio_seleccion": c.seleccion})
    # ---------------------------------------------------------------- 7. prueba (una sola vez)
    avisar(0.70, "Reentrenando con entrenamiento + validación y evaluando la prueba (una sola vez)")
    trva = pd.concat([tr_df, va_df], ignore_index=True) if c.reentrenar_con_validacion else tr_df
    Xf, yf, ff, fof = arr(trva)
    Xpr, ypr, fpr, fopr = arr(pr_df)
    p_ref_pr = M.frecuencia_climatologica(tr_df, pr_df, "_grupo", umbral=c.umbral_sequia)
    finales, pr_pred, pr_met = {}, {}, {}
    for m in nombres:
        par = res["modelos"][m]["mejores_params"]
        par = par.get("alpha", par.get("p")) if m in HIBRIDOS else par
        if m == "xgboost":   # mismo número de árboles que fijó la parada temprana
            from .modelos import XGBParada
            mod = XGBParada(**par, n_estimators=res["modelos"][m]["n_arboles"], random_state=c.semilla,
                            n_jobs=FIJOS["xgboost"]["n_jobs"]).fit(Xf, yf)
        else:
            mod = reentrenar(m, par, Xf, yf, ff, fof, c.semilla, h, emb, params_bases, c.n_internos_hibridos,
                             c.stacking_positivo, final=True)
        finales[m] = mod
        pr_pred[m] = mod.predict(Xpr)
        q = {"80": calib[m]["q80"], "95": calib[m]["q95"]}
        pr_met[m] = M.evaluar_completo(pr_df.assign(_p=pr_pred[m]), "_p", calib[m]["sigma"], p_ref_pr,
                                       c.referencias, c.umbral_sequia, q)
    # referencias como pronósticos
    refs = {"climatologia": np.zeros(len(pr_df))}
    for nom, col in c.referencias.items():
        if col in pr_df:
            refs[nom] = pr_df[col].to_numpy(float)
    for nom, v in refs.items():
        dd = pr_df.assign(_p=v).dropna(subset=["_p"])
        pr_met[nom] = M.regresion(dd["y_spi3"], dd["_p"])
        pr_met[nom]["ss_climatologia"] = M.habilidad(dd["y_spi3"], dd["_p"], np.zeros(len(dd)))
    res["prueba_evaluada_en"] = datetime.now().isoformat(timespec="seconds")
    # ---------------------------------------------------------------- 8. inferencia robusta
    avisar(0.78, "Intervalos bootstrap y pruebas de Diebold-Mariano")
    prd = pr_df.assign(**{f"pred_{m}": pr_pred[m] for m in nombres},
                       **{f"ref_{k}": v for k, v in refs.items()})
    prd.to_csv(out_dir / "predicciones_prueba.csv", index=False)
    perd = {m: E.perdida_por_fecha(prd, f"pred_{m}") for m in nombres}
    perd_ref = {k: E.perdida_por_fecha(prd.dropna(subset=[f"ref_{k}"]), f"ref_{k}") for k in refs}
    dm_rows = []
    for ref in refs:
        pv = {}
        for m in nombres:
            r = E.diebold_mariano(perd[m], perd_ref[ref], h)
            pv[m] = r["p"]
            dm_rows.append({"familia": f"frente a {ref}", "a": m, "b": ref, **r})
        adj = E.holm(pv)
        for row in dm_rows:
            if row["familia"] == f"frente a {ref}":
                row["p_holm"] = adj.get(row["a"], np.nan)
    pares = {}
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            r = E.diebold_mariano(perd[a], perd[b], h)
            pares[f"{a}|{b}"] = r["p"]
            dm_rows.append({"familia": "entre modelos", "a": a, "b": b, **r})
    adj = E.holm(pares)
    for row in dm_rows:
        if row["familia"] == "entre modelos":
            row["p_holm"] = adj.get(f"{row['a']}|{row['b']}", np.nan)
    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(out_dir / "diebold_mariano.csv", index=False)
    ic = {}
    for m in nombres:
        col = f"pred_{m}"
        ic[m] = {
            "ss_climatologia": E.bootstrap_bloques(
                prd, lambda x, col=col: M.habilidad(x["y_spi3"], x[col], np.zeros(len(x))),
                c.n_bootstrap, c.bloque_bootstrap, semilla=c.semilla),
            "rmse": E.bootstrap_bloques(prd, lambda x, col=col: rmse(x["y_spi3"], x[col]), c.n_bootstrap,
                                        c.bloque_bootstrap, semilla=c.semilla)}
    g = f"pred_{ganador}"
    s_g = calib[ganador]["sigma"]
    ic[ganador]["bss"] = E.bootstrap_bloques(
        prd.assign(_pref=p_ref_pr),
        lambda x: M.bss(M.prob_sequia(x[g], s_g, c.umbral_sequia), (x["y_spi3"] <= c.umbral_sequia).astype(float),
                        x["_pref"]), c.n_bootstrap, c.bloque_bootstrap, semilla=c.semilla)
    for m in nombres:
        pr_met[m]["ss_ic95"] = ic[m]["ss_climatologia"]
        pr_met[m]["rmse_ic95"] = ic[m]["rmse"]
    pd.DataFrame(pr_met).T.to_csv(out_dir / "metricas_prueba.csv")
    # adopción: superar a la climatología y a la persistencia operativa con p de Holm < 0,05
    def p_holm(a, b):
        x = dm_df[(dm_df["a"] == a) & (dm_df["b"] == b)]
        return float(x["p_holm"].iloc[0]) if len(x) else np.nan
    adop = {}
    for m in nombres:
        ok_c = pr_met[m]["ss_climatologia"] > 0 and p_holm(m, "climatologia") < 0.05
        ro = c.referencia_operativa
        ok_p = (ro not in refs) or (pr_met[m].get(f"ss_{ro}", -1) > 0 and p_holm(m, ro) < 0.05)
        adop[m] = {"supera_climatologia": bool(ok_c), "supera_persistencia_operativa": bool(ok_p),
                   "cumple_regla": bool(ok_c and ok_p)}
    res["adopcion"] = adop
    res["adopcion_base"] = "objetivo"
    # ---------------------------------------------------------------- calificación contra el juez (habilidad real)
    juez = None
    if c.col_juez and c.col_juez in prd and prd[c.col_juez].notna().any():
        avisar(0.82, "Calificando la prueba contra el juez independiente (habilidad real)")
        juez = _evaluar_juez(c, prd, nombres, calib, tr_df, h, ganador)
        pd.DataFrame(juez["metricas"]).T.to_csv(out_dir / "metricas_prueba_juez.csv")
        juez["dm"].to_csv(out_dir / "diebold_mariano_juez.csv", index=False)
        res["metricas_prueba_juez"] = juez["metricas"]
        res["n_pares_juez"] = juez["n"]
        res["adopcion_objetivo"] = adop
        res["adopcion"] = juez["adopcion"]
        res["adopcion_base"] = "juez"
    # ---------------------------------------------------------------- estabilidad entre periodos y grupos
    est = []
    cortes = {"grupo": prd["_grupo"]}
    if "is_sierra" in prd:
        cortes["region"] = np.where(prd["is_sierra"] > 0.5, "sierra", "costa")
    if "oni" in prd:
        cortes["fase_enos"] = np.select([prd["oni"] >= 0.5, prd["oni"] <= -0.5], ["El Niño", "La Niña"], "neutral")
    cortes["quinquenio"] = (prd["date"].dt.year // 5 * 5).astype(str)
    for nombre_corte, v in cortes.items():
        for val in pd.unique(v):
            x = prd[v == val]
            if len(x) < 20:
                continue
            est.append({"corte": nombre_corte, "valor": val, "n": len(x),
                        "ss_climatologia": M.habilidad(x["y_spi3"], x[g], np.zeros(len(x))),
                        "rmse": rmse(x["y_spi3"], x[g])})
    est_df = pd.DataFrame(est)
    est_df.to_csv(out_dir / "estabilidad.csv", index=False)
    # ---------------------------------------------------------------- SHAP
    if c.shap:
        avisar(0.86, f"SHAP de {ETIQUETAS[ganador]}")
        try:
            sv, metodo = valores_shap(finales[ganador], Xf, Xpr, c.n_shap, c.semilla)
            imp = importancia_global(sv)
            imp.rename("shap_abs_medio").to_csv(out_dir / "shap_importancia.csv")
            sv.to_csv(out_dir / "shap_valores_prueba.csv", index=False)
            res["shap"] = {"metodo": metodo, "estabilidad": estabilidad_kendall(sv), "top10": imp.head(10).to_dict()}
        except Exception as e:  # noqa: BLE001
            res["shap"] = {"error": str(e)}
    # ---------------------------------------------------------------- deriva
    der = E.deriva(trva, pr_df, preds)
    der.to_csv(out_dir / "deriva.csv", index=False)
    res["deriva"] = {"n_importante": int((der["estado"] == "deriva importante").sum()),
                     "n_moderada": int((der["estado"] == "cambio moderado").sum())}
    # ---------------------------------------------------------------- sensibilidad
    avisar(0.92, "Análisis de sensibilidad")
    sens = {}
    rng = np.random.default_rng(c.semilla)
    if c.sensibilidad_ruido:
        Xr = Xpr + rng.normal(0, 1, Xpr.shape) * Xf.std().to_numpy() * c.sensibilidad_ruido
        sens["ruido"] = {"fraccion_de": c.sensibilidad_ruido, "rmse_base": pr_met[ganador]["rmse"],
                         "rmse_con_ruido": rmse(ypr, finales[ganador].predict(Xr))}
    par_g = res["modelos"][ganador]["mejores_params"]
    par_g = par_g.get("alpha", par_g.get("p")) if ganador in HIBRIDOS else par_g
    for nom, cols in (c.sensibilidad_sin or {}).items():
        quitar = [x for x in cols if x in preds]
        if not quitar:
            continue
        keep = [x for x in preds if x not in quitar]
        mod = reentrenar(ganador, par_g, Xf[keep], yf, ff, fof, c.semilla, h, emb, params_bases,
                         c.n_internos_hibridos, c.stacking_positivo, final=True)
        p = mod.predict(Xpr[keep])
        sens[f"sin_{nom}"] = {"quitadas": quitar, "rmse": rmse(ypr, p), "ss_climatologia": M.habilidad(ypr, p, 0 * p)}
    for sem in c.semillas_extra:
        mod = reentrenar(ganador, par_g, Xf, yf, ff, fof, int(sem), h, emb, params_bases, c.n_internos_hibridos,
                         c.stacking_positivo, final=True)
        sens.setdefault("semillas", []).append({"semilla": int(sem), "rmse": rmse(ypr, mod.predict(Xpr))})
    if c.sensibilidad_loso and trva["_grupo"].nunique() > 2:
        loso = []
        for gr in sorted(trva["_grupo"].unique()):
            m_tr = (trva["_grupo"] != gr).to_numpy()
            m_pr = (pr_df["_grupo"] == gr).to_numpy()
            if m_pr.sum() < 10:
                continue
            mod = reentrenar(ganador, par_g, Xf[m_tr], yf[m_tr], ff[m_tr], fof[m_tr], c.semilla, h, emb,
                             params_bases, c.n_internos_hibridos, c.stacking_positivo, final=True)
            loso.append({"grupo_excluido": gr, "rmse": rmse(ypr[m_pr], mod.predict(Xpr[m_pr]))})
        sens["excluir_un_grupo"] = loso
    res["sensibilidad"] = sens
    # ---------------------------------------------------------------- registro
    avisar(0.97, "Guardando modelos y registro")
    rango = {"min": Xf.min().to_dict(), "max": Xf.max().to_dict()}
    referencia_deriva = Xf.sample(min(2000, len(Xf)), random_state=c.semilla)
    hashes = {}
    (out_dir / "modelos").mkdir(exist_ok=True)
    for m in nombres:
        paquete = {"nombre": m, "etiqueta": ETIQUETAS[m], "modelo": finales[m], "predictores": preds,
                   "sigma": calib[m]["sigma"], "q_conformal": {"80": calib[m]["q80"], "95": calib[m]["q95"]},
                   "umbral_sequia": c.umbral_sequia, "horizonte": h, "rango_entrenamiento": rango,
                   "referencia_deriva": referencia_deriva, "parametros": res["modelos"][m]["mejores_params"],
                   "sha256_datos": huella, "versiones": versiones(), "creado": datetime.now().isoformat()}
        hashes[m] = guardar_modelo(paquete, out_dir / "modelos" / f"{m}.joblib")
    res["sha256_modelos"] = hashes
    resumen = {
        "etiqueta": c.etiqueta, "carpeta": str(out_dir), "sha256_datos": huella, "versiones": versiones(),
        "config": c.a_dict(), "particion": part.resumen, "pliegues_cv": cv.resumen(),
        "duracion_min": round((time.perf_counter() - t_inicio) / 60, 2), **res,
        "metricas_validacion": val_met, "metricas_prueba": pr_met}
    guardar_json(resumen, out_dir / "resumen.json")
    avisar(1.0, "Listo")
    return {"resumen": resumen, "carpeta": out_dir, "cv": cv_df, "seleccion": tab_sel,
            "validacion": pd.DataFrame(val_met).T, "prueba": pd.DataFrame(pr_met).T, "dm": dm_df,
            "predicciones_prueba": prd, "estabilidad": est_df, "deriva": der, "modelos": finales,
            "X_ajuste": Xf}


def predecir(paquete: dict, nuevo: pd.DataFrame) -> pd.DataFrame:
    """Pronóstico con un modelo guardado: SPI-3, probabilidad de sequía, intervalos conformales y aplicabilidad."""
    preds = paquete["predictores"]
    faltan = [p for p in preds if p not in nuevo]
    if faltan:
        raise ValueError(f"Faltan predictores: {faltan}")
    X = nuevo[preds].astype(float)
    yhat = paquete["modelo"].predict(X)
    out = nuevo.copy()
    out["spi3_pronosticado"] = yhat
    out["prob_sequia"] = M.prob_sequia(yhat, paquete["sigma"], paquete["umbral_sequia"])
    for nivel, q in paquete["q_conformal"].items():
        out[f"inf_{nivel}"] = yhat - q
        out[f"sup_{nivel}"] = yhat + q
    lo = pd.Series(paquete["rango_entrenamiento"]["min"])
    hi = pd.Series(paquete["rango_entrenamiento"]["max"])
    fuera = (X < lo[preds]) | (X > hi[preds])
    out["fuera_de_rango"] = fuera.any(axis=1)
    out["variables_fuera_de_rango"] = fuera.apply(lambda r: ", ".join(r.index[r]), axis=1)
    return out
