"""Contenido de los cuatro tipos de reporte, calculado a partir de datos reales del sistema."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.models.entities import (AuditLog, Dataset, DatasetVersion, Deployment, Experiment, Job, MLModel,
                                     ModelVersion, Prediction, Station, User)
from backend.services.datasets import active_version, load_observations
from ml.algorithms.individual import LABELS
from ml.eda.eda import run_eda
from ml.viz import figures as F
from reporting.builder import Documento, Tabla


def _source_label(db: Session) -> tuple[str, DatasetVersion | None]:
    dv = active_version(db)
    if dv is None:
        return "Sin dataset activo", None
    ds = dv.dataset
    tag = "DATOS SINTÉTICOS (semilla, no reales)" if ds.is_synthetic else ds.source.institution
    return f"{ds.name} v{dv.version} – {tag} – {ds.source.url or 'generado localmente'} (SHA-256 {dv.sha256[:12]}…)", dv


def _latest_experiment(db: Session, task: str | None = None) -> Experiment | None:
    q = select(Experiment).where(Experiment.status == "FINALIZADO")
    if task:
        q = q.where(Experiment.task == task)
    return db.execute(q.order_by(Experiment.id.desc())).scalars().first()


def operacional(db: Session, user: User, days: int = 30) -> Documento:
    s = get_settings()
    fuente, dv = _source_label(db)
    doc = Documento("Reporte operacional del sistema", "Operacional", user.full_name, fuente, s.app_version)
    since = datetime.now(timezone.utc) - timedelta(days=days)
    ev = pd.read_sql(select(AuditLog.module, AuditLog.status, func.count().label("eventos")).where(AuditLog.ts >= since)
                     .group_by(AuditLog.module, AuditLog.status), db.connection())
    doc.h(f"1. Actividad del sistema (últimos {days} días)")
    total = int(ev["eventos"].sum()) if len(ev) else 0
    err = int(ev.loc[ev["status"] == "ERROR", "eventos"].sum()) if len(ev) else 0
    doc.tabla(Tabla(ev.rename(columns={"module": "Módulo", "status": "Estado", "eventos": "Eventos"}), "Eventos registrados por módulo y estado",
                    "n.º de eventos", "Bitácora de auditoría (PostgreSQL, tabla audit_log)",
                    f"Se registraron {total} eventos, de los cuales {err} ({(err / total * 100 if total else 0):.1f} %) terminaron en error.",
                    limitaciones="Incluye accesos de usuarios y procesos automáticos."))
    pr = pd.read_sql(select(Station.code.label("estacion"), Prediction.task, Prediction.alert_level, func.count().label("n"))
                     .join(Station, Station.id == Prediction.station_id).where(Prediction.created_at >= since)
                     .group_by(Station.code, Prediction.task, Prediction.alert_level), db.connection())
    doc.h("2. Predicciones emitidas")
    n_alert = int(pr.loc[pr["alert_level"].str.startswith("ALERTA"), "n"].sum()) if len(pr) else 0
    doc.tabla(Tabla(pr.rename(columns={"estacion": "Estación", "task": "Tarea", "alert_level": "Nivel", "n": "Predicciones"}),
                    "Predicciones por estación, tarea y nivel de alerta", "n.º de predicciones", "Tabla predictions",
                    f"Se emitieron {int(pr['n'].sum()) if len(pr) else 0} predicciones; {n_alert} con nivel de alerta.",
                    limitaciones="Las alertas son de apoyo y no sustituyen avisos oficiales."))
    jobs = pd.read_sql(select(Job.id, Job.kind, Job.status, Job.progress, Job.message, Job.created_at).order_by(Job.id.desc()).limit(20), db.connection())
    jobs["created_at"] = jobs["created_at"].astype(str).str[:19]
    doc.h("3. Procesos e incidencias")
    n_err = int((jobs["status"] == "ERROR").sum())
    doc.tabla(Tabla(jobs.rename(columns={"id": "ID", "kind": "Proceso", "status": "Estado", "progress": "Avance", "message": "Mensaje", "created_at": "Creado"}),
                    "Últimos procesos en segundo plano", "avance: fracción 0–1", "Tabla jobs",
                    f"{len(jobs)} procesos listados; {n_err} con error (incidencias)."))
    if dv is not None:
        obs = load_observations(db, dv.id)
        from ml.eda.eda import reference_spi
        spi = reference_spi(obs)
        last = spi["date"].max()
        cur = spi[spi["date"] == last][["station_code", "precip_mm", "spi1", "spi3", "spi6", "spi12"]].round(2)
        from ml.preprocessing.spi import spi_category
        cur["categoria_spi3"] = cur["spi3"].map(spi_category)
        doc.h("4. Seguimiento de indicadores de sequía")
        n_seq = int((cur["spi3"] <= -1).sum())
        doc.tabla(Tabla(cur, f"Indicadores SPI al último mes disponible ({last:%m/%Y})", "precipitación mm/mes; SPI adimensional", fuente,
                        f"{n_seq} de {len(cur)} puntos se encuentran en sequía según SPI-3 (≤ −1).",
                        limitaciones="SPI calculado con el periodo de referencia 1991–2020 (o el registro disponible)."))
        geo = cur.merge(pd.DataFrame([{"station_code": st.code, "lat": st.latitude, "lon": st.longitude} for st in db.execute(select(Station)).scalars()]),
                        on="station_code")
        doc.figura(F.station_map(geo.dropna(subset=["spi3"]), "spi3", f"SPI-3 por punto – {last:%m/%Y}", fuente, "SPI-3"))
        doc.conclusiones.append(f"Al {last:%m/%Y}, {n_seq} punto(s) presentan sequía según SPI-3.")
    doc.conclusiones.append(f"La tasa de errores operacionales del periodo es {(err / total * 100 if total else 0):.1f} %.")
    return doc


def gestion(db: Session, user: User) -> Documento:
    s = get_settings()
    fuente, dv = _source_label(db)
    doc = Documento("Reporte de gestión – indicadores, tendencias y recomendaciones", "Gestión", user.full_name, fuente, s.app_version)
    kpi = {
        "Usuarios activos": db.execute(select(func.count()).select_from(User).where(User.is_active.is_(True))).scalar(),
        "Datasets registrados": db.execute(select(func.count()).select_from(Dataset)).scalar(),
        "Experimentos finalizados": db.execute(select(func.count()).select_from(Experiment).where(Experiment.status == "FINALIZADO")).scalar(),
        "Modelos en producción": db.execute(select(func.count()).select_from(ModelVersion).where(ModelVersion.stage == "produccion")).scalar(),
        "Predicciones totales": db.execute(select(func.count()).select_from(Prediction)).scalar(),
        "Despliegues": db.execute(select(func.count()).select_from(Deployment)).scalar(),
    }
    doc.h("1. Indicadores clave (KPI)")
    doc.tabla(Tabla(pd.DataFrame(list(kpi.items()), columns=["Indicador", "Valor"]), "KPI de la plataforma", "conteos", "Base de datos PostgreSQL",
                    f"La plataforma tiene {kpi['Modelos en producción']} modelo(s) en producción y ha emitido {kpi['Predicciones totales']} predicciones."))
    prod = pd.read_sql(select(MLModel.task, MLModel.horizon, MLModel.name, ModelVersion.version, ModelVersion.selection_score)
                       .join(MLModel).where(ModelVersion.stage == "produccion"), db.connection())
    doc.h("2. Rendimiento de modelos en producción")
    doc.tabla(Tabla(prod.rename(columns={"task": "Tarea", "horizon": "Horizonte (meses)", "name": "Modelo", "version": "Versión",
                                         "selection_score": "Puntaje de selección"}), "Modelos en producción", "puntaje 0–1", "Registro de modelos",
                    "Modelos seleccionados por criterio multicriterio sobre validación cruzada temporal."))
    if dv is not None:
        obs = load_observations(db, dv.id)
        eda = run_eda(obs)
        doc.h("3. Tendencias hidroclimáticas")
        tr = pd.DataFrame(eda["tendencias"]).round(4)
        sig = tr[tr["p_valor"] < 0.05] if len(tr) else tr
        doc.tabla(Tabla(tr.rename(columns={"station_code": "Estación", "tau": "τ de Kendall", "p_valor": "p", "pendiente_sen_mm_anio": "Pendiente de Sen (mm/año)"}),
                        "Tendencia de la precipitación anual (Mann–Kendall / Sen)", "mm/año", fuente,
                        f"{len(sig)} de {len(tr)} puntos muestran tendencia significativa (p < 0,05).",
                        limitaciones="Prueba sin corrección por autocorrelación; series cortas reducen la potencia."))
        sp = pd.DataFrame(eda["serie_spi3"])
        sp["date"] = pd.to_datetime(sp["date"])
        reg = sp.groupby(sp["date"].dt.year)["spi3"].apply(lambda s: (s <= -1).mean() * 100).reset_index(name="pct_meses_sequia")
        doc.figura(F.trend_line(reg, "date", "pct_meses_sequia", "Porcentaje anual de meses-punto en sequía (SPI-3 ≤ −1)", "Año",
                                "Meses en sequía (%)", fuente))
        comp = pd.DataFrame(eda["por_estacion"]).round(2)
        doc.h("4. Comparaciones entre puntos")
        doc.tabla(Tabla(comp, "Climatología por punto de observación", "mm; °C; m s. n. m.", fuente,
                        f"La precipitación anual media varía entre {comp['precip_anual_media'].min():.0f} y {comp['precip_anual_media'].max():.0f} mm.",
                        observaciones="La costa es hiperárida; la sierra concentra la oferta hídrica de las cuencas."))
    exp = _latest_experiment(db)
    if exp:
        doc.h("5. Resultado del último experimento")
        doc.p(f"Experimento «{exp.name}» ({exp.task}, h = {exp.horizon}): ganador {exp.summary.get('etiqueta')} con "
              f"{exp.summary.get('metrica')} = {exp.summary.get('prueba', float('nan')):.3f} en la prueba independiente.")
    doc.conclusiones += [
        "Priorizar la vigilancia en los puntos con SPI-3 ≤ −1 y en la estación lluviosa (dic–abr), donde los déficits afectan más la oferta.",
        "Incorporar series de estaciones SENAMHI/ANA para validar los pronósticos basados en grilla.",
        "Revisar mensualmente la deriva de datos y reentrenar si el error operacional supera 1,25 veces el error de validación.",
    ]
    return doc


def cientifico(db: Session, user: User, experiment_id: int | None = None) -> Documento:
    from backend.services.mlops import experiment_predictions, experiment_results
    s = get_settings()
    fuente, dv = _source_label(db)
    exp = db.get(Experiment, experiment_id) if experiment_id else _latest_experiment(db)
    doc = Documento("Reporte científico – pronóstico de SPI-3 y riesgo de sequía en La Libertad", "Científico", user.full_name, fuente, s.app_version)
    doc.h("1. Metodología (CRISP-DM)")
    doc.p("Se sigue CRISP-DM: comprensión del problema (déficit hídrico en cuencas de La Libertad), comprensión y preparación de datos "
          "(control de calidad, SPI gamma con periodo de referencia de entrenamiento, rezagos, ENSO), modelado (Random Forest, XGBoost, SVM "
          "y dos híbridos: stacking temporal y votación ponderada por error inverso), evaluación (validación de origen móvil, prueba "
          "independiente posterior a la fecha de corte, pruebas estadísticas) y despliegue (API, registro de modelos, monitoreo).")
    if dv is not None:
        eda = run_eda(load_observations(db, dv.id))
        doc.h("2. Análisis exploratorio")
        doc.tabla(Tabla(pd.DataFrame(eda["descriptivos"]).round(3), "Estadística descriptiva de las variables", "ver columna «unidad»", fuente,
                        f"{eda['n_registros']} registros mensuales de {eda['n_estaciones']} puntos ({eda['periodo'][0]} a {eda['periodo'][1]}). "
                        "La precipitación presenta fuerte asimetría positiva.",
                        limitaciones="; ".join(eda["sesgos"])))
        doc.figura(F.corr_heatmap(eda["correlacion_spearman"], fuente))
        doc.figura(F.spi_histogram(eda["spi3"], fuente))
        doc.figura(F.climatology(pd.DataFrame(eda["climatologia_mensual"]), fuente))
    if exp is None:
        doc.p("No existe un experimento finalizado: entrene modelos para completar las secciones de evaluación.")
        return doc
    res = experiment_results(exp)
    test = experiment_predictions(exp, "prueba")
    metric, win = res["metrica_principal"], res["seleccion"]["ganador"]
    doc.h(f"3. Entrenamiento y evaluación (experimento {exp.id}: {res['tarea']}, horizonte {res['horizonte_meses']} mes(es))")
    d = res["datos"]
    doc.p(f"Entrenamiento: {d['periodo_entrenamiento'][0]} – {d['periodo_entrenamiento'][1]} ({d['filas_entrenamiento']} filas); "
          f"prueba independiente: {d['periodo_prueba'][0]} – {d['periodo_prueba'][1]} ({d['filas_prueba']} filas). "
          f"Validación de origen móvil con {len(d['pliegues_cv'])} pliegues y brecha de h meses. Optuna (TPE) con {res['configuracion']['n_trials']} ensayos por modelo.")
    rows = []
    for m, r in res["modelos"].items():
        rows.append({"Modelo": LABELS[m], f"{metric} CV": r["cv_metricas"][metric], "Desv. CV": r["cv_desv"],
                     f"{metric} prueba": r["prueba_metricas"][metric],
                     "IC95 prueba": f"[{r['prueba_ic95'][metric][0]:.3f}, {r['prueba_ic95'][metric][1]:.3f}]" if r["prueba_ic95"][metric][0] is not None else "—",
                     "Entrenamiento (s)": round(r["train_time_s"], 1)})
    comp = pd.DataFrame(rows).round(4)
    doc.tabla(Tabla(comp, "Matriz comparativa de los cinco modelos", f"{metric} (adimensional)", f"Experimento {exp.id}",
                    f"El modelo ganador es {LABELS[win]}. " + " ".join(res["seleccion"]["notas"]),
                    observaciones=res["seleccion"]["regla"]))
    doc.figura(F.model_comparison(res, metric, "prueba", f"Experimento {exp.id}"))
    doc.figura(F.cv_folds(res, f"Experimento {exp.id}"))
    if res["tarea"] == "regresion":
        doc.figura(F.pred_vs_obs(test, win, f"Experimento {exp.id}"))
        doc.figura(F.residuals(test, win, f"Experimento {exp.id}"))
    else:
        models = list(res["modelos"])
        doc.figura(F.roc_curves(test, models, f"Experimento {exp.id}"))
        doc.figura(F.pr_curves(test, models, f"Experimento {exp.id}"))
        doc.figura(F.confusion(res["modelos"][win]["prueba_metricas"], win, f"Experimento {exp.id}"))
        doc.figura(F.calibration(test, win, f"Experimento {exp.id}"))
    doc.h("4. Validación estadística")
    fr = res["pruebas_estadisticas"]["friedman"]
    chi, pv = fr["friedman"].get("estadistico"), fr["friedman"].get("p_valor")
    doc.p(f"Friedman sobre pliegues: χ² = {chi:.2f}, p = {pv:.4f}. " if chi is not None and pv is not None else "Friedman: no calculable. ")
    doc.p(fr.get("nota", ""))
    dm = pd.DataFrame([{"Comparación": k, "DM (HLN)": v["estadistico"], "p": v["p_valor"], "p Holm": v["p_ajustado_holm"]}
                       for k, v in res["pruebas_estadisticas"]["diebold_mariano_cv"].items()]).round(4)
    nsig = int((dm["p Holm"] < 0.05).sum())
    doc.tabla(Tabla(dm, "Pruebas de Diebold–Mariano pareadas (CV, pérdida cuadrática)", "estadístico t; p-valores", f"Experimento {exp.id}",
                    f"{nsig} de {len(dm)} comparaciones son significativas tras corrección de Holm (α = 0,05). Estadístico negativo: el primer modelo tiene menor pérdida.",
                    limitaciones="Se promedian pérdidas entre estaciones por mes para reducir dependencia espacial."))
    rb = res["robustez"]
    rob = pd.DataFrame({k: v for k, v in rb.items()}).round(4)
    rob.index = [LABELS[i] for i in rob.index]
    doc.tabla(Tabla(rob.reset_index().rename(columns={"index": "Modelo"}), "Robustez ante perturbaciones de las entradas (prueba)", metric,
                    f"Experimento {exp.id}", "Se añade ruido gaussiano proporcional a la desviación de entrenamiento y se elimina el ONI; "
                    "una degradación pequeña indica robustez."))
    doc.h("5. Explicabilidad")
    ex = res["explicabilidad"]
    doc.figura(F.shap_bar(ex["shap_global"]["importancia"], f"Importancia global SHAP – {LABELS[win]}", f"Experimento {exp.id}"))
    est = ex["estabilidad_shap"]
    doc.p(f"Estabilidad de la jerarquía SHAP (bootstrap): τ de Kendall medio = {est['kendall_tau_media']:.2f}; Jaccard top-10 = {est['jaccard_top10_media']:.2f}. "
          + ex["advertencia"])
    if res.get("transferencia_loso"):
        doc.figura(F.loso_bar(res["transferencia_loso"], metric, f"Experimento {exp.id}"))
    doc.conclusiones += [
        f"El modelo seleccionado ({LABELS[win]}) obtiene {metric} = {res['modelos'][win]['prueba_metricas'][metric]:.3f} en el periodo de prueba independiente.",
        "La selección se basó exclusivamente en validación cruzada temporal y criterios definidos a priori.",
        "Las explicaciones SHAP/LIME describen contribución predictiva y no causalidad.",
        "Limitación principal: el SPI mide déficit de precipitación; no reemplaza un balance hídrico con caudales y demandas.",
    ]
    if dv is not None and dv.dataset.is_synthetic:
        doc.conclusiones.insert(0, "ADVERTENCIA: resultados obtenidos con DATOS SINTÉTICOS de prueba; no tienen validez científica sobre la región.")
    return doc


def auditoria(db: Session, user: User, days: int = 30) -> Documento:
    s = get_settings()
    doc = Documento("Reporte de auditoría", "Auditoría", user.full_name, "Bitácora de auditoría (PostgreSQL, audit_log)", s.app_version)
    since = datetime.now(timezone.utc) - timedelta(days=days)
    acc = pd.read_sql(select(AuditLog.username, AuditLog.operation, AuditLog.status, func.count().label("n"))
                      .where(AuditLog.ts >= since, AuditLog.module == "auth").group_by(AuditLog.username, AuditLog.operation, AuditLog.status), db.connection())
    fails = int(acc.loc[(acc["status"] == "ERROR"), "n"].sum()) if len(acc) else 0
    doc.h("1. Accesos")
    doc.tabla(Tabla(acc.rename(columns={"username": "Usuario", "operation": "Operación", "status": "Estado", "n": "Eventos"}),
                    f"Eventos de autenticación (últimos {days} días)", "n.º de eventos", "audit_log",
                    f"{fails} intentos fallidos de autenticación u operaciones de sesión con error."))
    act = pd.read_sql(select(AuditLog.username, AuditLog.module, func.count().label("n")).where(AuditLog.ts >= since)
                      .group_by(AuditLog.username, AuditLog.module).order_by(func.count().desc()), db.connection())
    doc.h("2. Acciones de usuarios")
    doc.tabla(Tabla(act.rename(columns={"username": "Usuario", "module": "Módulo", "n": "Eventos"}), "Acciones por usuario y módulo",
                    "n.º de eventos", "audit_log", f"{act['username'].nunique() if len(act) else 0} usuarios con actividad registrada."))
    chg = pd.read_sql(select(AuditLog.ts, AuditLog.username, AuditLog.module, AuditLog.operation, AuditLog.status)
                      .where(AuditLog.ts >= since, AuditLog.module.in_(["usuarios", "roles", "admin", "modelos", "datos"]),
                             ~AuditLog.operation.like("GET %")).order_by(AuditLog.id.desc()).limit(80), db.connection())
    chg["ts"] = chg["ts"].astype(str).str[:19]
    doc.h("3. Cambios y eventos relevantes")
    doc.tabla(Tabla(chg.rename(columns={"ts": "Fecha (UTC)", "username": "Usuario", "module": "Módulo", "operation": "Operación", "status": "Estado"}),
                    "Cambios de configuración, datos, usuarios y modelos", "—", "audit_log",
                    f"{len(chg)} eventos de modificación en el periodo (máx. 80 listados)."))
    from backend.audit.service import verify_chain
    v = verify_chain(db)
    doc.h("4. Integridad de la bitácora")
    doc.p(f"Se verificaron {v['eventos_verificados']} eventos encadenados con HMAC-SHA256. Resultado: "
          f"{'ÍNTEGRA – sin alteraciones detectadas' if v['integra'] else 'ALTERADA en eventos ' + str(v['eventos_alterados'])}.")
    doc.conclusiones += [f"Integridad de la bitácora: {'verificada' if v['integra'] else 'comprometida'}.",
                         f"Intentos/operaciones de autenticación fallidos en el periodo: {fails}."]
    return doc


BUILDERS = {"operacional": operacional, "gestion": gestion, "cientifico": cientifico, "auditoria": auditoria}
