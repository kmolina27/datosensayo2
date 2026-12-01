import io
import re
import unicodedata
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Laboratorio de preparación y EDA", page_icon="🧹", layout="wide")

EXPECTED_COLUMNS = [
    "id_estudiante", "facultad", "horario_estudio", "participacion_clase",
    "asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra",
    "uso_tutorias", "nota_corte1", "nota_corte2", "nota_final", "comentario_retro",
]
NUMERIC_HINTS = [
    "asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra",
    "nota_corte1", "nota_corte2", "nota_final",
]
SPANISH_NUMBERS = {
    "cero": 0.0, "uno": 1.0, "una": 1.0, "dos": 2.0, "tres": 3.0,
    "cuatro": 4.0, "cinco": 5.0,
    "uno punto cinco": 1.5, "dos punto cinco": 2.5, "tres punto cinco": 3.5,
    "cuatro punto cinco": 4.5,
}


def clean_name(value):
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return value or "columna"


def unique_names(names):
    used, out = {}, []
    for name in names:
        base = clean_name(name)
        used[base] = used.get(base, 0) + 1
        out.append(base if used[base] == 1 else f"{base}_{used[base]}")
    return out


def read_uploaded(uploaded):
    raw = uploaded.getvalue()
    if uploaded.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    last_error = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
        except Exception as exc:
            last_error = exc
    raise ValueError(f"No se pudo interpretar el archivo: {last_error}")


def normalize_numeric(series):
    def convert(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, float, np.number)):
            return float(value)
        text = str(value).strip().lower().replace(",", ".")
        text = " ".join(text.split())
        if text in SPANISH_NUMBERS:
            return SPANISH_NUMBERS[text]
        text = re.sub(r"[^0-9.\-]", "", text)
        try:
            return float(text)
        except (ValueError, TypeError):
            return np.nan
    return series.map(convert)


def infer_types(df, threshold=0.80):
    converted = df.copy()
    report = []
    for col in converted.columns:
        if pd.api.types.is_numeric_dtype(converted[col]):
            continue
        candidate = normalize_numeric(converted[col])
        ratio = candidate.notna().sum() / max(converted[col].notna().sum(), 1)
        if col in NUMERIC_HINTS or ratio >= threshold:
            before = converted[col].dtype
            converted[col] = candidate
            report.append(f"{col}: {before} → numérico ({ratio:.0%} convertible)")
    return converted, report


def audit(df):
    return pd.DataFrame({
        "columna": df.columns,
        "tipo": [str(df[c].dtype) for c in df.columns],
        "no_nulos": [int(df[c].notna().sum()) for c in df.columns],
        "faltantes": [int(df[c].isna().sum()) for c in df.columns],
        "faltantes_pct": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
        "unicos": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })


def treat_outliers(series, method, factor, lower_q, upper_q):
    s = pd.to_numeric(series, errors="coerce")
    if method == "IQR":
        q1, q3 = s.quantile([0.25, 0.75]); spread = q3 - q1
        low, high = q1 - factor * spread, q3 + factor * spread
    else:
        low, high = s.quantile(lower_q), s.quantile(upper_q)
    mask = (s < low) | (s > high)
    return s.clip(low, high), mask, float(low), float(high)


st.title("🧹 Laboratorio de preprocesamiento, limpieza y EDA")
st.caption("Cargue un CSV o Excel con la misma estructura. Puede usar el botón o arrastrar el archivo sobre el área de carga.")
uploaded = st.file_uploader("Archivo de datos", type=["csv", "xlsx", "xls"], accept_multiple_files=False)

if uploaded is None:
    st.info("Esperando un archivo. Columnas esperadas: " + ", ".join(EXPECTED_COLUMNS))
    st.stop()

try:
    original = read_uploaded(uploaded)
except Exception as exc:
    st.error(str(exc)); st.stop()

if original.empty:
    st.error("El archivo no contiene registros."); st.stop()

with st.sidebar:
    st.header("1. Estructura")
    normalize_names = st.checkbox("Normalizar nombres de columnas", True)

working = original.copy()
if normalize_names:
    working.columns = unique_names(working.columns)

expected_present = [c for c in EXPECTED_COLUMNS if c in working.columns]
expected_missing = [c for c in EXPECTED_COLUMNS if c not in working.columns]
extra_columns = [c for c in working.columns if c not in EXPECTED_COLUMNS]

with st.sidebar:
    selected_cols = st.multiselect("Columnas que se conservarán", list(working.columns), default=list(working.columns))
    if not selected_cols:
        st.error("Seleccione al menos una columna."); st.stop()
    working = working[selected_cols].copy()
    st.header("2. Limpieza")
    strip_text = st.checkbox("Recortar espacios en texto", True)
    empty_to_na = st.checkbox("Convertir textos vacíos a faltantes", True)
    drop_duplicates = st.checkbox("Eliminar filas duplicadas", True)
    numeric_threshold = st.slider("Umbral para inferir columnas numéricas", 0.50, 1.00, 0.80, 0.05)

if strip_text or empty_to_na:
    for col in working.select_dtypes(include="object"):
        if strip_text:
            working[col] = working[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        if empty_to_na:
            working[col] = working[col].replace(r"^\s*$", np.nan, regex=True)

rows_before = len(working)
if drop_duplicates:
    working = working.drop_duplicates().copy()
duplicates_removed = rows_before - len(working)
working, conversion_report = infer_types(working, numeric_threshold)

numeric_cols = working.select_dtypes(include=np.number).columns.tolist()
non_numeric_cols = [c for c in working.columns if c not in numeric_cols]

with st.sidebar:
    st.header("3. Imputación")
    impute_cols = st.multiselect("Columnas a imputar", list(working.columns), default=[c for c in working.columns if working[c].isna().any()])
    num_strategy = st.selectbox("Método numérico", ["Mediana", "Media", "Constante"])
    num_constant = st.number_input("Constante numérica", value=0.0, disabled=num_strategy != "Constante")
    cat_strategy = st.selectbox("Método categórico", ["Moda", "Constante"])
    cat_constant = st.text_input("Constante categórica", value="Sin dato", disabled=cat_strategy != "Constante")

imputation_log = []
for col in impute_cols:
    missing = int(working[col].isna().sum())
    if missing == 0:
        continue
    if col in numeric_cols:
        fill = working[col].median() if num_strategy == "Mediana" else working[col].mean() if num_strategy == "Media" else num_constant
    else:
        mode = working[col].mode(dropna=True)
        fill = (mode.iloc[0] if not mode.empty else cat_constant) if cat_strategy == "Moda" else cat_constant
    working[col] = working[col].fillna(fill)
    imputation_log.append(f"{col}: {missing} valores → {fill}")

with st.sidebar:
    st.header("4. Atípicos")
    outlier_cols = st.multiselect("Columnas para ajuste", numeric_cols)
    outlier_method = st.selectbox("Regla", ["IQR", "Percentiles"])
    outlier_action = st.selectbox("Acción", ["Winsorizar (recortar)", "Eliminar filas"])
    iqr_factor = st.slider("Factor IQR", 0.5, 3.0, 1.5, 0.1, disabled=outlier_method != "IQR")
    lower_pct, upper_pct = st.slider("Percentiles inferior/superior", 0.0, 1.0, (0.01, 0.99), 0.01, disabled=outlier_method != "Percentiles")

outlier_log, combined_mask = [], pd.Series(False, index=working.index)
for col in outlier_cols:
    clipped, mask, low, high = treat_outliers(working[col], outlier_method, iqr_factor, lower_pct, upper_pct)
    combined_mask |= mask.fillna(False)
    outlier_log.append(f"{col}: {int(mask.sum())} valores fuera de [{low:.3g}, {high:.3g}]")
    if outlier_action == "Winsorizar (recortar)":
        working[col] = clipped
if outlier_cols and outlier_action == "Eliminar filas":
    working = working.loc[~combined_mask].copy()

# Optional value replacements and renaming
st.sidebar.header("5. Ajustes manuales")
rename_col = st.sidebar.selectbox("Columna para renombrar", ["(ninguna)"] + list(working.columns))
new_name = st.sidebar.text_input("Nuevo nombre", disabled=rename_col == "(ninguna)")
if rename_col != "(ninguna)" and new_name.strip():
    candidate = clean_name(new_name) if normalize_names else new_name.strip()
    if candidate != rename_col and candidate in working.columns:
        st.sidebar.error("El nuevo nombre ya existe.")
    else:
        working = working.rename(columns={rename_col: candidate})

replace_col = st.sidebar.selectbox("Columna para reemplazar valores", ["(ninguna)"] + list(working.columns))
old_value = st.sidebar.text_input("Valor actual", disabled=replace_col == "(ninguna)")
new_value = st.sidebar.text_input("Valor nuevo", disabled=replace_col == "(ninguna)")
if replace_col != "(ninguna)" and old_value != "":
    if pd.api.types.is_numeric_dtype(working[replace_col]):
        try:
            working[replace_col] = working[replace_col].replace(float(old_value), float(new_value))
        except ValueError:
            st.sidebar.warning("Para una columna numérica, ambos valores deben ser números.")
    else:
        working[replace_col] = working[replace_col].replace(old_value, new_value)

# Main content
m1, m2, m3, m4 = st.columns(4)
m1.metric("Filas originales", f"{len(original):,}")
m2.metric("Filas finales", f"{len(working):,}", delta=len(working)-len(original))
m3.metric("Columnas finales", len(working.columns))
m4.metric("Faltantes finales", int(working.isna().sum().sum()))

if expected_missing:
    st.warning("Faltan columnas de la estructura de referencia: " + ", ".join(expected_missing))
if extra_columns:
    st.info("Columnas adicionales detectadas: " + ", ".join(extra_columns))

tab_data, tab_quality, tab_eda, tab_trends, tab_log = st.tabs(["Datos", "Calidad", "EDA", "Tendencias", "Bitácora"])

with tab_data:
    st.subheader("Vista previa del resultado")
    st.dataframe(working, use_container_width=True, height=430)
    csv_bytes = working.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇️ Descargar CSV limpio", csv_bytes, "datos_limpios.csv", "text/csv", use_container_width=True)

with tab_quality:
    st.subheader("Perfil por columna")
    st.dataframe(audit(working), use_container_width=True, hide_index=True)
    q = audit(working).sort_values("faltantes_pct")
    fig = px.bar(q, x="faltantes_pct", y="columna", orientation="h", title="Porcentaje de faltantes", labels={"faltantes_pct":"Faltantes (%)", "columna":"Columna"})
    st.plotly_chart(fig, use_container_width=True)

with tab_eda:
    num_now = working.select_dtypes(include=np.number).columns.tolist()
    cat_now = [c for c in working.columns if c not in num_now]
    if num_now:
        target = st.selectbox("Variable numérica", num_now, key="eda_num")
        color = st.selectbox("Segmentar por", ["(sin segmentar)"] + cat_now, key="eda_color")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(working, x=target, color=None if color == "(sin segmentar)" else color, marginal="box", nbins=25, title=f"Distribución de {target}")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.box(working, y=target, x=None if color == "(sin segmentar)" else color, points="outliers", title=f"Caja y atípicos de {target}")
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(working[num_now].describe().T, use_container_width=True)
        if len(num_now) >= 2:
            corr_method = st.selectbox("Método de correlación", ["pearson", "spearman", "kendall"])
            corr = working[num_now].corr(method=corr_method)
            heat = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale="RdBu", reversescale=True, text=np.round(corr.values, 2), texttemplate="%{text}"))
            heat.update_layout(title=f"Matriz de correlación ({corr_method})")
            st.plotly_chart(heat, use_container_width=True)
    if cat_now:
        category = st.selectbox("Variable categórica", cat_now, key="eda_cat")
        counts = working[category].fillna("(faltante)").astype(str).value_counts().head(30).reset_index()
        counts.columns = [category, "frecuencia"]
        st.plotly_chart(px.bar(counts, x=category, y="frecuencia", title=f"Frecuencias de {category}"), use_container_width=True)

with tab_trends:
    if not working.empty:
        x_options = list(working.columns) + ["(índice de fila)"]
        x_col = st.selectbox("Eje X / secuencia", x_options, index=len(x_options)-1)
        numeric_now = working.select_dtypes(include=np.number).columns.tolist()
        y_cols = st.multiselect("Variables Y", numeric_now, default=numeric_now[:1])
        group_options = [c for c in working.columns if c not in numeric_now]
        group = st.selectbox("Agrupar/color", ["(ninguno)"] + group_options)
        agg = st.selectbox("Agregación cuando hay grupos", ["Media", "Mediana", "Suma", "Conteo"])
        chart_type = st.selectbox("Tipo de gráfica", ["Línea", "Dispersión", "Barras"])
        rolling = st.slider("Media móvil (1 = desactivada)", 1, min(30, max(1, len(working))), 1)
        trend = working.copy().reset_index(drop=True)
        if x_col == "(índice de fila)":
            trend["_secuencia"] = np.arange(1, len(trend)+1); x_plot = "_secuencia"
        else:
            x_plot = x_col
            try:
                parsed = pd.to_datetime(trend[x_plot], errors="coerce")
                if parsed.notna().mean() > 0.8:
                    trend[x_plot] = parsed
            except Exception:
                pass
        if y_cols:
            if group != "(ninguno)":
                funcs = {"Media":"mean", "Mediana":"median", "Suma":"sum", "Conteo":"count"}
                trend = trend.groupby([x_plot, group], dropna=False)[y_cols].agg(funcs[agg]).reset_index()
            long = trend.melt(id_vars=[x_plot] + ([] if group == "(ninguno)" else [group]), value_vars=y_cols, var_name="variable", value_name="valor")
            color_col = group if group != "(ninguno)" else "variable"
            if rolling > 1 and group == "(ninguno)":
                long["valor"] = long.groupby("variable")["valor"].transform(lambda s: s.rolling(rolling, min_periods=1).mean())
            if chart_type == "Línea":
                fig = px.line(long, x=x_plot, y="valor", color=color_col, markers=True)
            elif chart_type == "Dispersión":
                fig = px.scatter(long, x=x_plot, y="valor", color=color_col, trendline=None)
            else:
                fig = px.bar(long, x=x_plot, y="valor", color=color_col, barmode="group")
            fig.update_layout(title="Tendencias configurables", xaxis_title=x_col, yaxis_title="Valor")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Seleccione al menos una variable Y numérica.")

with tab_log:
    st.subheader("Bitácora reproducible")
    entries = [
        f"Archivo: {uploaded.name}",
        f"Ejecución: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Duplicados eliminados: {duplicates_removed}",
        f"Columnas conservadas: {', '.join(selected_cols)}",
    ] + conversion_report + imputation_log + outlier_log
    for item in entries:
        st.write("• " + item)
    st.caption("Los ajustes se recalculan automáticamente cada vez que cambia un control.")
