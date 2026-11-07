"""Módulo «Datos e imágenes»: carga guiada, metadatos, exploración, grupos y estadística descriptiva."""
from __future__ import annotations

import functools
import json
from datetime import date

import pandas as pd
import streamlit as st

from frontend.components import api, ui
from ml.viz import image_figures as IF
from reporting.builder import Tabla

AVISO = ("Las imágenes son **información visual complementaria**. La plataforma no infiere sequía, caudal ni disponibilidad "
         "hídrica a partir del color, no calcula índices espectrales sin bandas y calibración documentadas y no reemplaza "
         "los avisos de SENAMHI o ANA. No cargue imágenes de demostración como si fueran un dataset público.")
STATUS_ICON = {"borrador": "📝", "validado": "✅", "activo": "🟢", "archivado": "📦"}
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".tif": "image/tiff", ".tiff": "image/tiff",
        ".jp2": "image/jp2", ".j2k": "image/jp2"}


def _export_cb(ds_id: int, tipo: str, nombre: str, formato: str) -> None:
    try:
        api.post("/images/audit-export", json={"dataset_id": ds_id, "tipo": tipo, "nombre": nombre[:200], "formato": formato})
    except api.ApiError:
        pass


@st.cache_data(ttl=600, show_spinner=False, max_entries=500)
def _png(uid: str, size: int, bands: str | None, stretch: str, _tok: str) -> bytes:
    params = {"max_side": size, "stretch": stretch}
    if bands:
        params["bands"] = bands
    return api.get(f"/images/items/{uid}/preview", params=params, raw=True)


def _tok() -> str:
    return st.session_state.get("token", "")


def render() -> None:
    ui.reset_counters("imagenes")
    ui.header("🖼️ Datos e imágenes", "Ingestión segura de imágenes de datasets públicos, metadatos, grupos y estadística descriptiva",
              "**Flujo:** 1) identifique el dataset público (fuente y licencia), 2) seleccione y prevalide los archivos, 3) complete metadatos "
              "y grupos, 4) confirme la carga, 5) valide grupos y particiones, 6) consulte la estadística descriptiva.\n\n"
              "Los formatos se validan por su **contenido real** (no por la extensión) y los archivos se guardan en disco con un nombre interno "
              "seguro y su huella SHA-256. Las acciones de carga, edición, activación y exportación quedan en la bitácora.")
    st.info(AVISO, icon="ℹ️")
    try:
        cfg = api.get("/images/config")
        datasets = api.get("/images/datasets")
    except api.ApiError as e:
        api.show_error(e)
        return
    tabs = st.tabs(["📚 Datasets", "⬆️ Cargar imágenes", "🔍 Explorar", "📝 Metadatos", "🧩 Grupos y particiones", "📊 Estadística descriptiva"])
    with tabs[0]:
        _tab_datasets(cfg, datasets)
    with tabs[1]:
        _tab_upload(cfg, datasets)
    ds = _selector(datasets, "img_sel")
    for i, fn in ((2, _tab_explore), (3, _tab_metadata), (4, _tab_groups), (5, _tab_stats)):
        with tabs[i]:
            if ds is None:
                _empty(cfg)
            else:
                fn(cfg, ds)


def _empty(cfg: dict) -> None:
    st.info("Todavía no hay datasets de imágenes. Vaya a **⬆️ Cargar imágenes**, identifique la fuente pública y su licencia, y cargue los archivos.")
    _formats_table(cfg)


def _formats_table(cfg: dict) -> None:
    rows = [{"Formato": k, "Habilitado": "sí" if v["habilitado"] else "no", "Extensiones": ", ".join(v["extensiones"]), "Lector": v["lector"],
             "Nota": v.get("motivo", "")} for k, v in cfg["formatos"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    lim = cfg["limites"]
    st.caption(f"Límites: {lim['max_archivo_mb']} MB por archivo · {lim['max_total_mb']} MB por carga · {lim['max_archivos']} archivos por carga · "
               f"{lim['max_megapixeles']} MP por imagen. {cfg['zip_motivo']}")


def _selector(datasets: list[dict], key: str) -> dict | None:
    vis = [d for d in datasets]
    if not vis:
        return None
    labels = {d["id"]: f"{STATUS_ICON.get(d['status'], '')} {d['name']} ({d['code']}, {d['status']}, {d['n_imagenes']} img.)" for d in vis}
    default = st.session_state.get("img_ds_id")
    ids = list(labels)
    idx = ids.index(default) if default in ids else 0
    with st.sidebar:
        sel = st.selectbox("Dataset de imágenes", ids, index=idx, format_func=labels.get, key=key)
    st.session_state.img_ds_id = sel
    return next(d for d in vis if d["id"] == sel)


# --------------------------------------------------------------------------- datasets
def _tab_datasets(cfg: dict, datasets: list[dict]) -> None:
    if not datasets:
        _empty(cfg)
        return
    df = pd.DataFrame([{"ID": d["id"], "Código": d["code"], "Nombre": d["name"], "Estado": d["status"], "Imágenes": d["n_imagenes"],
                        "Organización": d["organization"], "Licencia": d["license"], "URL / DOI": d.get("url") or d.get("doi") or "no proporcionado",
                        "Descarga": str(d["acquired_on"]), "Procedencia": "completa" if not d["procedencia_incompleta"] else "; ".join(d["procedencia_incompleta"])}
                       for d in datasets])
    ui.tabla(Tabla(df, "Datasets de imágenes registrados", "conteos; fechas AAAA-MM-DD", "Base de datos de la plataforma",
                   f"{len(df)} dataset(s); {int((df['Estado'] == 'activo').sum())} activo(s). Sólo un dataset validado o activo tiene procedencia pública y "
                   "grupos sin errores bloqueantes.", limitaciones="La licencia y la URL son las declaradas por quien registró el dataset."),
             "img_ds_list", on_export=functools.partial(_export_cb, datasets[0]["id"], "tabla"))
    st.subheader("Cambiar estado")
    ds = {d["id"]: d for d in datasets}
    c1, c2 = st.columns([2, 1])
    sel = c1.selectbox("Dataset", list(ds), format_func=lambda i: f"{ds[i]['name']} ({ds[i]['status']})", key="img_state_ds")
    target = c2.selectbox("Nuevo estado", ["validado", "activo", "archivado", "borrador"], key="img_state_target")
    others = [i for i in ds if i != sel and ds[i]["status"] == "activo"]
    repl = st.selectbox("Reemplaza al dataset activo (opcional; el reemplazado se archiva)", [None] + others,
                        format_func=lambda i: "— ninguno —" if i is None else ds[i]["name"], key="img_state_repl") if target == "activo" else None
    motivo = st.text_input("Motivo", key="img_state_reason")
    conf = st.checkbox("Confirmo la operación", key="img_state_conf") if target in ("activo", "archivado") else False
    allowed = api.can("imagenes:eliminar") if target == "archivado" else api.can("imagenes:editar")
    if st.button("Aplicar estado", disabled=not allowed, help=None if allowed else "Su rol no permite esta acción"):
        try:
            r = api.post(f"/images/datasets/{sel}/estado", json={"estado": target, "confirmar": conf, "motivo": motivo or None, "reemplaza_id": repl})
            st.success(r["mensaje"])
            st.rerun()
        except api.ApiError as e:
            api.show_error(e)


# --------------------------------------------------------------------------- carga guiada
def _tab_upload(cfg: dict, datasets: list[dict]) -> None:
    if not api.can("imagenes:crear"):
        st.info("Su rol permite consultar imágenes, pero no cargarlas.")
        _formats_table(cfg)
        return
    st.markdown("#### Paso 1 · Identificar el dataset público")
    mode = st.radio("Destino", ["Nuevo dataset", "Agregar a un dataset existente"], horizontal=True, key="img_up_mode",
                    index=0 if not datasets else 1)
    target = None
    if mode == "Nuevo dataset":
        with st.form("img_new_ds"):
            st.caption("Campos con * son obligatorios. Indique la URL pública o el DOI: sin ellos el dataset no podrá validarse ni activarse.")
            c1, c2 = st.columns(2)
            name = c1.text_input("Nombre del dataset *")
            org = c2.text_input("Institución, portal o autor responsable *")
            url = c1.text_input("URL pública", placeholder="https://…")
            doi = c2.text_input("DOI", placeholder="10.xxxx/…")
            lic = c1.text_input("Licencia *", placeholder="p. ej., CC BY 4.0")
            terms = c2.text_input("Condiciones de reutilización")
            ver = c1.text_input("Versión del dataset")
            acq = c2.date_input("Fecha de descarga *", value=date.today(), max_value=date.today())
            region = c1.text_input("Región", value="La Libertad")
            basin = c2.text_input("Cuenca o zona")
            country = c1.text_input("País", value="Perú")
            cit = c2.text_input("Cita recomendada")
            purpose = st.text_area("Propósito analítico")
            crit = st.text_input("Criterio de agrupación", placeholder="p. ej., misma escena satelital / mismo vuelo / mismo sitio")
            lim = st.text_area("Limitaciones conocidas")
            if st.form_submit_button("Registrar dataset (borrador)", type="primary"):
                body = {"name": name, "organization": org, "url": url or None, "doi": doi or None, "license": lic, "license_terms": terms or None,
                        "version": ver or None, "acquired_on": str(acq), "region": region or None, "basin": basin or None, "country": country or None,
                        "citation": cit or None, "purpose": purpose or None, "group_criterion": crit or None, "limitations": lim or None}
                try:
                    d = api.post("/images/datasets", json=body)
                    st.session_state.img_ds_id = d["id"]
                    st.success(f"Dataset «{d['name']}» registrado como borrador ({d['code']}). Continúe con el paso 2.")
                    st.rerun()
                except api.ApiError as e:
                    api.show_error(e)
        target = next((d for d in datasets if d["id"] == st.session_state.get("img_ds_id")), None) if datasets else None
        if target is None:
            return
        st.caption(f"Destino actual: **{target['name']}** ({target['status']})")
    else:
        opts = [d for d in datasets if d["status"] != "archivado"]
        if not opts:
            st.info("No hay datasets disponibles: registre uno nuevo.")
            return
        target = st.selectbox("Dataset", opts, format_func=lambda d: f"{d['name']} ({d['status']}, {d['n_imagenes']} img.)", key="img_up_target")
    if target["procedencia_incompleta"]:
        st.warning("Procedencia incompleta: " + "; ".join(target["procedencia_incompleta"]))

    st.markdown("#### Paso 2 · Seleccionar archivos")
    _formats_table(cfg)
    exts = sorted({e.lstrip(".") for v in cfg["formatos"].values() if v["habilitado"] for e in v["extensiones"]})
    nonce = st.session_state.get("img_up_nonce", 0)
    files = st.file_uploader("Imágenes", type=exts, accept_multiple_files=True, key=f"img_files_{nonce}")
    if not files:
        st.caption("Seleccione una o más imágenes para continuar.")
        return
    payload = [("files", (f.name, f.getvalue(), MIME.get("." + f.name.rsplit(".", 1)[-1].lower(), "application/octet-stream"))) for f in files]

    st.markdown("#### Paso 3 · Prevalidar")
    sig = tuple((f.name, f.size) for f in files)
    if st.session_state.get("img_pre_sig") != sig:
        try:
            st.session_state.img_pre = api.post("/images/prevalidate", files=payload, data={"dataset_id": target["id"]})
            st.session_state.img_pre_sig = sig
        except api.ApiError as e:
            api.show_error(e)
            return
    pre = st.session_state.img_pre
    rows = [{"Archivo": a["original_name"], "Estado": "✅ válido" if a["ok"] else "❌ rechazado", "Formato": a["fmt"] or "—",
             "Tamaño (KB)": round(a["size_bytes"] / 1024, 1), "Dimensiones": f"{a['width']}×{a['height']}" if a["width"] else "—",
             "Bandas": a["bands"], "Tipo": a["dtype"], "Georreferenciada": "sí" if a["is_georef"] else "no",
             "CRS": f"EPSG:{a['epsg']}" if a["epsg"] else (a["crs"] or "—"), "SHA-256": (a["sha256"] or "")[:12] + "…",
             "Problemas": "; ".join(a["errors"] + a["warnings"])} for a in pre["archivos"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    valid = [a for a in pre["archivos"] if a["ok"] and not any("no se guardará" in w for w in a["warnings"])]
    st.caption(f"{len(valid)} archivo(s) se guardarán; {len(pre['archivos']) - len(valid)} se rechazan o son duplicados.")
    if not valid:
        return

    st.markdown("#### Paso 4 · Metadatos comunes y por imagen")
    with st.expander("Metadatos comunes (se aplican a todas las imágenes; vacío = «no proporcionado»)", expanded=True):
        c1, c2, c3 = st.columns(3)
        common = {"site": c1.text_input("Sitio / estación", key="img_c_site"), "basin": c2.text_input("Cuenca", key="img_c_basin"),
                  "platform": c3.text_input("Plataforma / satélite", key="img_c_platform"), "sensor": c1.text_input("Sensor / cámara", key="img_c_sensor"),
                  "image_type": c2.text_input("Tipo de imagen", key="img_c_type"), "acquired_at": c3.text_input("Fecha de adquisición (AAAA-MM-DD)", key="img_c_date"),
                  "label": c1.text_input("Etiqueta / clase", key="img_c_label"), "label_source": c2.text_input("Fuente de la etiqueta", key="img_c_lsrc"),
                  "annotation_method": c3.text_input("Procedimiento de anotación", key="img_c_ann"),
                  "cloud_pct": c1.text_input("Nubosidad % (sólo si la fuente la da)", key="img_c_cloud"),
                  "notes": c2.text_input("Notas", key="img_c_notes")}
    st.markdown("#### Paso 5 · Asignar y validar grupos")
    strat = st.selectbox("Sugerir grupo por", ["Manual", "Sitio común", "Fecha (día)", "Prefijo del nombre (antes de «_»)", "Marcar todas como SIN_GRUPO"],
                         key="img_group_strat")

    def suggest(name: str, exif: str | None) -> str:
        if strat == "Sitio común":
            return common["site"] or ""
        if strat == "Fecha (día)":
            d = common["acquired_at"] or (exif or "")
            return d[:10].replace(":", "-")
        if strat.startswith("Prefijo"):
            return name.rsplit(".", 1)[0].split("_")[0]
        if strat.startswith("Marcar"):
            return cfg["sin_grupo"]
        return ""
    ed = pd.DataFrame([{"archivo": a["original_name"], "group_id": suggest(a["original_name"], a.get("exif_datetime")), "label": "", "acquired_at": "",
                        "site": "", "notes": ""} for a in valid])
    ed = st.data_editor(ed, hide_index=True, width="stretch", disabled=["archivo"], key=f"img_editor_{strat}_{nonce}",
                        column_config={"group_id": st.column_config.TextColumn("Grupo *", help=f"Obligatorio; use {cfg['sin_grupo']} si no aplica"),
                                       "label": "Etiqueta (opcional)", "acquired_at": "Fecha (sobrescribe la común)", "site": "Sitio (sobrescribe)", "notes": "Notas"})
    missing = ed[ed["group_id"].fillna("").str.strip() == ""]
    if len(missing):
        st.error(f"{len(missing)} imagen(es) sin grupo. Asigne un grupo o «{cfg['sin_grupo']}» antes de guardar.")
    else:
        st.success(f"Grupos: {ed['group_id'].nunique()} · " + ", ".join(f"{g} ({n})" for g, n in ed["group_id"].value_counts().items()))
        if (ed["group_id"] == cfg["sin_grupo"]).any():
            st.warning("Las imágenes SIN_GRUPO no permiten controlar la fuga entre particiones.")

    st.markdown("#### Paso 6 · Confirmar y guardar")
    st.markdown(f"- **Dataset:** {target['name']} ({target['code']}) · **Licencia:** {target['license']} · **Fuente:** {target.get('url') or target.get('doi') or 'no proporcionada'}\n"
                f"- **Archivos a guardar:** {len(valid)} · **Rechazados/duplicados:** {len(pre['archivos']) - len(valid)}\n"
                f"- **Grupos:** {ed['group_id'].nunique()}")
    conf = st.checkbox("Confirmo que las imágenes provienen de la fuente pública indicada y que su licencia permite este uso", key=f"img_conf_{nonce}")
    if st.button("Guardar imágenes", type="primary", disabled=bool(len(missing)) or not conf):
        per = {r["archivo"]: {k: v for k, v in r.items() if k != "archivo" and isinstance(v, str) and v.strip()} for r in ed.to_dict("records")}
        meta = {"comunes": {k: v for k, v in common.items() if v and v.strip()}, "por_archivo": per}
        keep = {a["original_name"] for a in valid}
        try:
            r = api.post(f"/images/datasets/{target['id']}/upload", files=[p for p in payload if p[1][0] in keep],
                         data={"metadata": json.dumps(meta, ensure_ascii=False)})
            st.success(f"{len(r['guardadas'])} imagen(es) guardadas en «{target['name']}».")
            if r["rechazadas"]:
                st.warning("Rechazadas: " + "; ".join(f"{x['archivo']}: {x['motivo']}" for x in r["rechazadas"]))
            st.session_state.img_up_nonce = nonce + 1
            st.session_state.pop("img_pre_sig", None)
            st.session_state.img_ds_id = target["id"]
        except api.ApiError as e:
            api.show_error(e)


# --------------------------------------------------------------------------- exploración
def _items(ds_id: int, **flt) -> dict:
    params = {k: v for k, v in flt.items() if v not in (None, "", "Todos")}
    return api.get(f"/images/datasets/{ds_id}/items", params=params)


def _tab_explore(cfg: dict, ds: dict) -> None:
    allit = _items(ds["id"], size=500)["items"]
    if not allit:
        st.info("Este dataset aún no tiene imágenes. Cárguelas en **⬆️ Cargar imágenes**.")
        return
    df = pd.DataFrame([{**{k: i[k] for k in ("uid", "original_name", "fmt", "group_id", "label", "partition", "status")},
                        "site": i["provided"].get("site"), "sensor": i["provided"].get("sensor")} for i in allit])
    with st.expander("Filtros", expanded=True):
        c = st.columns(4)
        opt = lambda col: ["Todos"] + sorted(df[col].dropna().astype(str).unique())  # noqa: E731
        f = {"group_id": c[0].selectbox("Grupo", opt("group_id"), key="img_f_g"), "label": c[1].selectbox("Etiqueta", opt("label"), key="img_f_l"),
             "partition": c[2].selectbox("Partición", opt("partition"), key="img_f_p"), "fmt": c[3].selectbox("Formato", opt("fmt"), key="img_f_f"),
             "site": c[0].selectbox("Sitio", opt("site"), key="img_f_s"), "sensor": c[1].selectbox("Sensor", opt("sensor"), key="img_f_se"),
             "status": c[2].selectbox("Estado", ["Todos", "activa", "excluida"], key="img_f_st")}
        use_dates = c[3].checkbox("Filtrar por fecha", key="img_f_d")
        if use_dates:
            rng = c[3].date_input("Rango", value=(date(1980, 1, 1), date.today()), key="img_f_rng")
            if isinstance(rng, tuple) and len(rng) == 2:
                f["desde"], f["hasta"] = str(rng[0]), str(rng[1])
    per_page = 12
    total = _items(ds["id"], size=1, **f)["total"]
    pages = max(1, -(-total // per_page))
    page = st.number_input(f"Página (de {pages}; {total} imágenes filtradas)", 1, pages, 1, key="img_page")
    res = _items(ds["id"], page=page, size=per_page, **f)
    st.caption("Las miniaturas son copias reducidas (vecino más cercano); los valores no uint8 se muestran con estiramiento por percentiles 2–98. "
               "El archivo original no se modifica.")
    cols = st.columns(4)
    for k, it in enumerate(res["items"]):
        with cols[k % 4]:
            try:
                st.image(_png(it["uid"], 256, None, "auto", _tok()), caption=f"{it['original_name'][:28]} · {it['group_id'] or 'sin grupo'}")
            except api.ApiError:
                st.caption(f"{it['original_name']}: vista previa no disponible")
    st.divider()
    names = {i["uid"]: i["original_name"] for i in allit}
    c1, c2 = st.columns(2)
    a = c1.selectbox("Detalle de imagen", list(names), format_func=names.get, key="img_det")
    b = c2.selectbox("Comparar con (opcional)", [None] + list(names), format_func=lambda u: "— ninguna —" if u is None else names[u], key="img_cmp")
    cols = st.columns(2 if b else 1)
    for col, uid in zip(cols, [a] + ([b] if b else [])):
        with col:
            _detail(next(i for i in allit if i["uid"] == uid), cfg)
    tab = pd.DataFrame([{"Imagen": i["original_name"], "UID": i["uid"][:8], "Formato": i["fmt"], "Ancho": i["width"], "Alto": i["height"], "Bandas": i["bands"],
                         "Tipo": i["dtype"], "Tamaño (KB)": round(i["size_bytes"] / 1024, 1), "Grupo": i["group_id"] or "sin grupo",
                         "Etiqueta": i["label"] or "no proporcionado", "Partición": i["partition"] or "—", "Fecha": i["provided"].get("acquired_at", "no proporcionado"),
                         "Sitio": i["provided"].get("site", "no proporcionado"), "Sensor": i["provided"].get("sensor", "no proporcionado"),
                         "Georref.": "sí" if i["is_georef"] else "no", "Estado": i["status"]} for i in allit])
    ui.tabla(Tabla(tab, "Imágenes del dataset (campos esenciales)", "px; KB", f"Dataset {ds['code']}",
                   f"{len(tab)} imágenes; {int((tab['Estado'] == 'activa').sum())} activas. «no proporcionado» indica metadatos que la fuente no declaró.",
                   limitaciones="Fechas, sitios y sensores son los declarados por la fuente o el usuario."),
             "img_tab_items", on_export=functools.partial(_export_cb, ds["id"], "tabla"))


def _detail(it: dict, cfg: dict) -> None:
    st.markdown(f"**{it['original_name']}** · {it['fmt']} · {it['width']}×{it['height']} px · {it['bands']} banda(s) · {it['dtype']}")
    bands, stretch = None, "auto"
    if it["bands"] > 1 and it["fmt"] in ("TIFF", "JP2"):
        sel = st.multiselect("Bandas a mostrar (1 = gris, 3 = RGB)", list(range(1, it["bands"] + 1)),
                             default=list(range(1, min(3, it["bands"]) + 1)), key=f"img_b_{it['uid']}", max_selections=3)
        bands = ",".join(map(str, sel)) if len(sel) in (1, 3) else None
        if sel and len(sel) == 2:
            st.warning("Seleccione 1 o 3 bandas.")
    stretch = st.radio("Escala de visualización", ["auto", "p2-98", "none"], horizontal=True, key=f"img_s_{it['uid']}",
                       format_func={"auto": "automática", "p2-98": "percentiles 2–98", "none": "sin estiramiento"}.get)
    try:
        png = _png(it["uid"], 1024, bands, "p2" if stretch == "p2-98" else stretch, _tok())
        info = api.get(f"/images/items/{it['uid']}/preview-info", params={"max_side": 1024, "stretch": "p2" if stretch == "p2-98" else stretch,
                                                                          **({"bands": bands} if bands else {})})
        st.image(png)
        notes = []
        if info.get("reducida"):
            notes.append(f"vista reducida (factor {info['factor_reduccion']}; original {it['width']}×{it['height']} px)")
        if info.get("reescalado_valores"):
            notes.append(f"valores reescalados para visualizar: {info['normalizacion']}")
        if notes:
            st.warning("Visualización: " + "; ".join(notes) + ". El archivo original no se modifica.")
    except api.ApiError as e:
        api.show_error(e)
    prov = {k: v for k, v in it["provided"].items()}
    comp = it["computed"]
    rows = [("Proporcionado", k, str(v)) for k, v in prov.items()] + \
           [("Proporcionado", "group_id", it["group_id"] or "no proporcionado"), ("Proporcionado", "label", it["label"] or "no proporcionado"),
            ("Proporcionado", "partition", it["partition"] or "no asignada")] + \
           [("Calculado", k, str(it[k])) for k in ("uid", "internal_name", "sha256", "size_bytes", "dtype", "crs", "epsg")] + \
           [("Calculado", k, str(comp.get(k, "no disponible"))) for k in ("resolution", "bounds", "nodata", "nodata_pct", "dhash", "reader")]
    st.dataframe(pd.DataFrame(rows, columns=["Origen", "Campo", "Valor"]), hide_index=True, width="stretch", height=300)
    if not it["is_georef"]:
        st.caption("Sin georreferenciación: no se muestran coordenadas ni resolución espacial.")


# --------------------------------------------------------------------------- metadatos
def _tab_metadata(cfg: dict, ds: dict) -> None:
    can_edit = api.can("imagenes:editar")
    st.markdown("#### Metadatos del dataset")
    fields = cfg["campos_dataset"]
    if not can_edit:
        st.caption("Sólo lectura (su rol no permite editar metadatos).")
    with st.form("img_ds_edit"):
        vals = {}
        c = st.columns(2)
        for k, f in enumerate(fields):
            lab = f["etiqueta"] + (" *" if f["origen"] == "obligatorio" else "")
            cur = ds.get(f["campo"])
            if f["tipo"] == "fecha":
                vals[f["campo"]] = str(c[k % 2].date_input(lab, value=date.fromisoformat(str(cur)[:10]) if cur else date.today(),
                                                           max_value=date.today(), disabled=not can_edit))
            else:
                vals[f["campo"]] = c[k % 2].text_input(lab, value=cur or "", disabled=not can_edit)
        st.caption(f"Calculados por la aplicación: código {ds['code']} · estado {ds['status']} · SHA-256 del paquete "
                   f"{(ds.get('package_sha256') or 'no calculado')[:16]}… · creado {str(ds['created_at'])[:19]}")
        motivo = st.text_input("Motivo del cambio *", disabled=not can_edit)
        if st.form_submit_button("Guardar cambios", disabled=not can_edit):
            changes = {k: (v or None) for k, v in vals.items() if str(v or "") != str(ds.get(k) or "")}
            if not changes:
                st.info("No hay cambios.")
            else:
                try:
                    api.put(f"/images/datasets/{ds['id']}", json={"cambios": changes, "motivo": motivo})
                    st.success(f"{len(changes)} campo(s) actualizados.")
                    st.rerun()
                except api.ApiError as e:
                    api.show_error(e)
    _history("dataset", str(ds["id"]))
    st.divider()
    st.markdown("#### Metadatos por imagen")
    items = _items(ds["id"], size=500)["items"]
    if not items:
        st.info("Sin imágenes.")
        return
    names = {i["uid"]: i["original_name"] for i in items}
    uid = st.selectbox("Imagen", list(names), format_func=names.get, key="img_meta_sel")
    it = next(i for i in items if i["uid"] == uid)
    with st.form("img_item_edit"):
        c = st.columns(3)
        vals = {}
        for k, f in enumerate(cfg["campos_imagen"]):
            cur = it.get(f["campo"]) if f["campo"] in ("group_id", "label", "partition") else it["provided"].get(f["campo"])
            if f["tipo"] == "particion":
                opts = ["", *cfg["particiones"]]
                vals[f["campo"]] = c[k % 3].selectbox(f["etiqueta"], opts, index=opts.index(cur) if cur in opts else 0, disabled=not can_edit)
            else:
                vals[f["campo"]] = c[k % 3].text_input(f["etiqueta"], value="" if cur is None else str(cur), disabled=not can_edit)
        motivo = st.text_input("Motivo de la corrección *", disabled=not can_edit, key="img_item_reason")
        if st.form_submit_button("Guardar", disabled=not can_edit):
            cur_of = lambda f: it.get(f) if f in ("group_id", "label", "partition") else it["provided"].get(f)  # noqa: E731
            changes = {k: (v or None) for k, v in vals.items() if str(v or "") != str(cur_of(k) or "")}
            if not changes:
                st.info("No hay cambios.")
            else:
                try:
                    api.put(f"/images/items/{uid}", json={"cambios": changes, "motivo": motivo})
                    st.success("Metadatos actualizados.")
                    st.rerun()
                except api.ApiError as e:
                    api.show_error(e)
    if api.can("imagenes:eliminar"):
        with st.expander("Excluir o reincorporar imagen (no borra el archivo)"):
            mot = st.text_input("Motivo", key="img_ex_reason")
            excl = it["status"] == "activa"
            if st.button("Excluir imagen" if excl else "Reincorporar imagen", key="img_ex_btn"):
                try:
                    api.post(f"/images/items/{uid}/estado", json={"excluir": excl, "motivo": mot})
                    st.rerun()
                except api.ApiError as e:
                    api.show_error(e)
    _history("imagen", uid)
    if can_edit:
        st.markdown("#### Edición por lotes de grupo, etiqueta y partición")
        bulk = pd.DataFrame([{"uid": i["uid"], "imagen": i["original_name"], "group_id": i["group_id"] or "", "label": i["label"] or "",
                              "partition": i["partition"] or ""} for i in items])
        new = st.data_editor(bulk, hide_index=True, width="stretch", disabled=["uid", "imagen"], key="img_bulk",
                             column_config={"partition": st.column_config.SelectboxColumn("partition", options=["", *cfg["particiones"]])})
        mot = st.text_input("Motivo del cambio por lotes", key="img_bulk_reason")
        if st.button("Guardar lote"):
            ch = {}
            for o, n in zip(bulk.to_dict("records"), new.to_dict("records")):
                diff = {k: (n[k] or None) for k in ("group_id", "label", "partition") if (o[k] or "") != (n[k] or "")}
                if diff:
                    ch[o["uid"]] = diff
            if not ch:
                st.info("No hay cambios.")
            else:
                try:
                    r = api.put(f"/images/datasets/{ds['id']}/items", json={"cambios": ch, "motivo": mot})
                    st.success(f"{r['modificadas']} imagen(es) modificadas.")
                    st.rerun()
                except api.ApiError as e:
                    api.show_error(e)


def _history(entity: str, eid: str) -> None:
    with st.expander("Historial de cambios"):
        try:
            h = api.get("/images/history", params={"entity": entity, "entity_id": eid})
        except api.ApiError as e:
            api.show_error(e)
            return
        if h:
            st.dataframe(pd.DataFrame(h), hide_index=True, width="stretch")
        else:
            st.caption("Sin cambios registrados.")


# --------------------------------------------------------------------------- grupos y particiones
def _tab_groups(cfg: dict, ds: dict) -> None:
    st.markdown(f"**Criterio de agrupación:** {ds.get('group_criterion') or '⚠ no documentado (edítelo en 📝 Metadatos)'}")
    exp = functools.partial(_export_cb, ds["id"], "tabla")
    if st.button("Validar grupos", type="primary", key="img_val_btn"):
        try:
            st.session_state.img_val = api.post(f"/images/datasets/{ds['id']}/validate-groups")
        except api.ApiError as e:
            api.show_error(e)
    rep = st.session_state.get("img_val")
    if rep:
        (st.success if rep["valido"] else st.error)(f"{'Sin errores bloqueantes' if rep['valido'] else 'Hay errores bloqueantes'} · "
                                                     f"{rep['n_imagenes']} imágenes activas en {rep['n_grupos']} grupo(s)")
        for m in rep["bloqueantes"]:
            st.error(m)
        for m in rep["advertencias"] + rep.get("procedencia", []):
            st.warning(m)
        for m in rep["informacion"]:
            st.info(m)
        if rep["grupos"]:
            ui.tabla(Tabla(pd.DataFrame(rep["grupos"]), "Integridad de los grupos", "imágenes; fechas; número de valores distintos",
                           f"Dataset {ds['code']}",
                           "Qué representa: tamaño, rango de fechas y heterogeneidad de metadatos de cada grupo. Unidad: grupo. "
                           f"Tamaño: {rep['n_grupos']} grupos. Resumen: conteos y número de valores distintos por campo. "
                           "Conclusión: grupos con varios sensores, sitios o licencias pueden mezclar condiciones distintas. "
                           "Relevancia: grupos coherentes permiten particiones sin fuga y evaluaciones honestas.",
                           limitaciones="La coherencia se evalúa con los metadatos declarados; no se inspecciona el contenido visual."), "img_val_groups", on_export=exp)
        if rep.get("clases_por_grupo"):
            ui.tabla(Tabla(pd.DataFrame(rep["clases_por_grupo"]), "Distribución de clases por grupo", "imágenes", f"Dataset {ds['code']}",
                           "Qué representa: imágenes de cada clase dentro de cada grupo. Unidad: imagen. Resumen: conteo. "
                           "Conclusión: clases concentradas en pocos grupos dificultan una partición representativa. "
                           "Relevancia: orienta la recolección de imágenes adicionales.",
                           limitaciones="Las etiquetas no se validan automáticamente."), "img_val_cls", on_export=exp)
        if rep["duplicados_exactos"]:
            ui.tabla(Tabla(pd.DataFrame(rep["duplicados_exactos"]), "Duplicados exactos", "imágenes", f"Dataset {ds['code']}",
                           "Imágenes con idéntico SHA-256 (comprobación exacta). Si están en grupos distintos producen fuga.",
                           limitaciones="Sólo detecta copias idénticas byte a byte."), "img_val_dup", on_export=exp)
        if rep["posibles_redundantes"]:
            ui.tabla(Tabla(pd.DataFrame(rep["posibles_redundantes"]), "Posibles imágenes redundantes (aproximado)", "distancia de Hamming (bits)",
                           f"Dataset {ds['code']}", "Pares con huella perceptual dHash muy similar (≤ 5 de 64 bits). Revise si son la misma escena.",
                           limitaciones="Comprobación aproximada: puede haber falsos positivos (escenas homogéneas) y falsos negativos (recortes, rotaciones)."),
                     "img_val_near", on_export=exp)
        pdiag = rep.get("particion")
        if pdiag and pdiag.get("tabla"):
            st.markdown(f"**Partición guardada:** {pdiag['estado']}")
            for m in pdiag["motivos"]:
                st.caption(f"• {m}")
    st.divider()
    st.markdown("#### Partición por grupos (sin fuga)")
    st.caption("Se usa `GroupShuffleSplit` para proponer entrenamiento/validación/prueba por grupo y `GroupKFold` sólo como diagnóstico. "
               "No se usa partición aleatoria por imagen: imágenes de la misma escena o campaña están correlacionadas.")
    c = st.columns(5)
    tr = c[0].number_input("Entrenamiento", 0.05, 0.9, 0.7, 0.05, key="img_p_tr")
    va = c[1].number_input("Validación", 0.05, 0.9, 0.15, 0.05, key="img_p_va")
    te = c[2].number_input("Prueba", 0.05, 0.9, 0.15, 0.05, key="img_p_te")
    seed = c[3].number_input("Semilla", 0, 10_000, 42, key="img_p_seed")
    k = c[4].number_input("Pliegues (GroupKFold)", 2, 20, 5, key="img_p_k")
    b1, b2, b3 = st.columns(3)
    body = {"entrenamiento": tr, "validacion": va, "prueba": te, "semilla": int(seed), "n_pliegues": int(k)}
    if b1.button("Proponer partición", key="img_p_prop"):
        _partition({**body, "metodo": "group_shuffle", "aplicar": False}, ds)
    if b2.button("Diagnóstico GroupKFold", key="img_p_kf"):
        _partition({**body, "metodo": "group_kfold"}, ds)
    if api.can("imagenes:editar"):
        mot = st.text_input("Motivo para aplicar la partición", key="img_p_reason")
        if b3.button("Aplicar partición propuesta", key="img_p_apply"):
            _partition({**body, "metodo": "group_shuffle", "aplicar": True, "motivo": mot or None}, ds)
    out = st.session_state.get("img_part")
    if out:
        if "pliegues" in out:
            ui.tabla(Tabla(pd.DataFrame(out["pliegues"]), "Diagnóstico de validación cruzada por grupos (GroupKFold)", "imágenes; grupos",
                           f"Dataset {ds['code']}", "Cada pliegue deja fuera grupos completos; pliegues con pocas imágenes o clases indican una evaluación inestable.",
                           limitaciones="Diagnóstico: no modifica las particiones."), "img_p_kf_tab", on_export=exp)
        else:
            (st.success if out["valida"] else st.warning)(f"Partición {'aplicada' if out['aplicada'] else 'propuesta'}: {out['estado']}")
            for m in out["motivos"]:
                st.caption(f"• {m}")
            ui.tabla(Tabla(pd.DataFrame(out["tabla"]), "Imágenes y grupos por partición", "imágenes; %; grupos", f"Dataset {ds['code']}",
                           "Qué representa: tamaño de cada partición. Unidad: imagen y grupo. Conclusión: ningún grupo debe repetirse entre particiones; "
                           "la proporción real puede diferir de la solicitada porque se reparten grupos completos.",
                           limitaciones="Con pocos grupos, la estimación de generalización es inestable."), "img_p_tab", on_export=exp)
            if out.get("clases"):
                ui.tabla(Tabla(pd.DataFrame(out["clases"]), "Clases por partición", "imágenes", f"Dataset {ds['code']}",
                               "Clases ausentes o con menos de 2 imágenes en alguna partición convierten la evaluación en exploratoria.",
                               limitaciones="Las etiquetas no se validan automáticamente."), "img_p_cls", on_export=exp)


def _partition(body: dict, ds: dict) -> None:
    try:
        st.session_state.img_part = api.post(f"/images/datasets/{ds['id']}/partition", json=body)
    except api.ApiError as e:
        api.show_error(e)


# --------------------------------------------------------------------------- estadística
def _tab_stats(cfg: dict, ds: dict) -> None:
    c1, c2 = st.columns(2)
    pixel = c1.checkbox("Incluir estadística por píxel", value=True, key="img_st_px", help="Muestreo reproducible por banda (semilla 42)")
    maxi = c2.number_input("Máximo de imágenes para el análisis por píxel", 1, 500, 60, key="img_st_max")
    try:
        s = api.get(f"/images/datasets/{ds['id']}/stats", params={"pixel": pixel, "max_images": int(maxi)})
    except api.ApiError as e:
        api.show_error(e)
        return
    im = s["imagen"]
    if not im.get("n_imagenes"):
        st.info("Sin imágenes activas: la estadística descriptiva aparecerá cuando cargue imágenes.")
        return
    src = f"Dataset {ds['code']} ({ds['name']})"
    expt, expf = functools.partial(_export_cb, ds["id"], "tabla"), functools.partial(_export_cb, ds["id"], "figura")
    st.markdown("### Nivel de archivo (unidad: imagen)")
    for key in ("cobertura", "dimensiones", "faltantes", "grupos_etiquetas", "geografia"):
        b = im.get(key)
        if b:
            tdf = pd.DataFrame(b["datos"])
            tdf = tdf.apply(lambda c: c.astype(str) if c.dtype == object else c)   # columnas mixtas (número/«—») como texto
            ui.tabla(Tabla(tdf, b["titulo"], b["unidades"], src, b["interpretacion"], limitaciones=b["limitaciones"]),
                     f"img_st_{key}", on_export=expt)
            if key == "dimensiones":
                ui.figura(IF.dims_scatter(b["dispersion"], src), "img_fig_dims", on_export=expf)
            if key == "faltantes":
                ui.figura(IF.missing_heatmap(b["mapa"], src), "img_fig_miss", on_export=expf)
            if key == "geografia":
                f = IF.coverage_map(b["extensiones"], src)
                if f:
                    ui.figura(f, "img_fig_geo", on_export=expf)
    bars = im["barras"]
    for k, title, xl, desc, rel in (("grupo", "Imágenes por grupo", "Grupo", "grupo", "Grupos pequeños limitan una partición sin fuga."),
                                    ("etiqueta", "Imágenes por clase o etiqueta", "Etiqueta", "clase o etiqueta", "Clases poco representadas limitan cualquier evaluación futura."),
                                    ("mes", "Imágenes por mes de adquisición", "Mes (AAAA-MM)", "mes de adquisición", "Muestra la cobertura temporal frente a la estación lluviosa (dic–abr)."),
                                    ("formato", "Imágenes por formato", "Formato", "formato", "Formatos distintos pueden requerir lectores y escalas diferentes.")):
        if bars.get(k):
            ui.figura(IF.bars(bars[k], title, xl, desc, src, rel), f"img_fig_{k}", on_export=expf)
    px = s.get("pixel")
    if px:
        st.markdown("### Nivel de píxel (unidad: píxel muestreado)")
        st.caption(f"Método: {px['metodo']['lectura']}; hasta {px['metodo']['muestra_por_banda']} píxeles por banda; semilla {px['metodo']['semilla']}.")
        if px["por_banda"]:
            tb = pd.DataFrame(px["por_banda"]).round(3)
            ui.tabla(Tabla(tb, "Estadística por banda y perfil radiométrico", "valores digitales sin calibrar", src, px["interpretacion"],
                           limitaciones=px["limitaciones"]), "img_st_px_tab", on_export=expt)
            for h in px["histogramas"][:12]:
                ui.figura(IF.band_histogram(h, src, px["metodo"]["muestra_por_banda"], px["metodo"]["semilla"]),
                          f"img_fig_h_{abs(hash(h['perfil'])) % 10**6}_{h['banda']}", on_export=expf)
        for o in px.get("omitidas", []):
            st.caption(f"Omitida: {o}")
    if api.can("imagenes:exportar") and st.toggle("Preparar libro Excel con todas las tablas", key="img_st_xlsx"):
        try:
            data = api.get(f"/images/datasets/{ds['id']}/stats.xlsx", raw=True)
            st.download_button("⬇ Estadística completa (Excel)", data, f"estadistica_imagenes_{ds['code']}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="img_st_xlsx_dl")
        except api.ApiError as e:
            api.show_error(e)
