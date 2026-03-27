import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Problema 3 - Delivery y Capacidad Operativa", layout="wide")

st.title("🛵 Problema 3 - Plataforma Digital de Delivery")
st.caption(
    "Aplicación en Streamlit para analizar un proceso secuencial de delivery "
    "con llegadas Poisson y tiempos exponenciales en preparación y despacho."
)

# =========================================================
# FUNCIONES TEÓRICAS
# =========================================================
def validate_mm1(lmbda: float, mu: float, stage_name: str) -> None:
    if lmbda <= 0 or mu <= 0:
        raise ValueError(f"En {stage_name}, λ y μ deben ser mayores que 0.")
    if lmbda >= mu:
        raise ValueError(
            f"En {stage_name}, el sistema no es estable porque λ ≥ μ. "
            f"Debe cumplirse λ < μ para un modelo M/M/1 estable."
        )


def mm1_metrics(lmbda: float, mu: float) -> dict:
    rho = lmbda / mu
    p0 = 1 - rho
    lq = rho**2 / (1 - rho)
    l = rho / (1 - rho)
    wq = lq / lmbda
    w = l / lmbda
    return {
        "rho": rho,
        "p0": p0,
        "lq": lq,
        "l": l,
        "wq_h": wq,
        "w_h": w,
        "wq_min": wq * 60,
        "w_min": w * 60,
    }


# =========================================================
# SIMULACIÓN DEL PROCESO SECUENCIAL
# =========================================================
def simulate_delivery_system(
    lmbda: float,
    mu_prep: float,
    mu_dispatch: float,
    n_orders: int,
    critical_threshold_min: float,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)

    interarrival = rng.exponential(scale=1 / lmbda, size=n_orders)
    arrivals = np.cumsum(interarrival)

    prep_service = rng.exponential(scale=1 / mu_prep, size=n_orders)
    dispatch_service = rng.exponential(scale=1 / mu_dispatch, size=n_orders)

    prep_start = np.zeros(n_orders)
    prep_end = np.zeros(n_orders)
    prep_wait = np.zeros(n_orders)

    dispatch_start = np.zeros(n_orders)
    dispatch_end = np.zeros(n_orders)
    dispatch_wait = np.zeros(n_orders)

    total_time = np.zeros(n_orders)

    for i in range(n_orders):
        if i == 0:
            prep_start[i] = arrivals[i]
        else:
            prep_start[i] = max(arrivals[i], prep_end[i - 1])

        prep_wait[i] = prep_start[i] - arrivals[i]
        prep_end[i] = prep_start[i] + prep_service[i]

        if i == 0:
            dispatch_start[i] = prep_end[i]
        else:
            dispatch_start[i] = max(prep_end[i], dispatch_end[i - 1])

        dispatch_wait[i] = dispatch_start[i] - prep_end[i]
        dispatch_end[i] = dispatch_start[i] + dispatch_service[i]

        total_time[i] = dispatch_end[i] - arrivals[i]

    df = pd.DataFrame(
        {
            "Pedido": np.arange(1, n_orders + 1),
            "Tiempo entre llegadas (h)": interarrival,
            "Instante de llegada (h)": arrivals,
            "Tiempo preparación (h)": prep_service,
            "Inicio preparación (h)": prep_start,
            "Fin preparación (h)": prep_end,
            "Espera preparación (h)": prep_wait,
            "Tiempo despacho (h)": dispatch_service,
            "Inicio despacho (h)": dispatch_start,
            "Fin despacho (h)": dispatch_end,
            "Espera despacho (h)": dispatch_wait,
            "Tiempo total pedido (h)": total_time,
        }
    )

    sim_metrics = {
        "espera_prep_prom_h": float(prep_wait.mean()),
        "espera_prep_prom_min": float(prep_wait.mean() * 60),
        "espera_dispatch_prom_h": float(dispatch_wait.mean()),
        "espera_dispatch_prom_min": float(dispatch_wait.mean() * 60),
        "tiempo_total_prom_h": float(total_time.mean()),
        "tiempo_total_prom_min": float(total_time.mean() * 60),
        "porcentaje_criticos": float((total_time * 60 > critical_threshold_min).mean()),
    }

    total_horizon = float(dispatch_end[-1]) if n_orders > 0 else 0.0
    util_prep = float(prep_service.sum() / total_horizon) if total_horizon > 0 else 0.0
    util_dispatch = float(dispatch_service.sum() / total_horizon) if total_horizon > 0 else 0.0

    sim_metrics["util_prep"] = util_prep
    sim_metrics["util_dispatch"] = util_dispatch

    return df, sim_metrics


def compare_scenarios(
    lmbda: float,
    mu_prep: float,
    mu_dispatch: float,
    threshold_min: float,
) -> pd.DataFrame:
    scenarios = [
        ("Base", lmbda, mu_prep, mu_dispatch),
        ("Mejora preparación +20%", lmbda, mu_prep * 1.20, mu_dispatch),
        ("Mejora despacho +20%", lmbda, mu_prep, mu_dispatch * 1.20),
        ("Mejora ambas +20%", lmbda, mu_prep * 1.20, mu_dispatch * 1.20),
    ]

    rows = []
    for name, lam, mup, mud in scenarios:
        stable = lam < mup and lam < mud
        if stable:
            prep = mm1_metrics(lam, mup)
            disp = mm1_metrics(lam, mud)
            total_w_min = prep["w_min"] + disp["w_min"]
            rows.append(
                {
                    "Escenario": name,
                    "λ": lam,
                    "μ preparación": mup,
                    "μ despacho": mud,
                    "ρ preparación": prep["rho"],
                    "ρ despacho": disp["rho"],
                    "W total teórico (min)": total_w_min,
                    "Cumple umbral": "Sí" if total_w_min <= threshold_min else "No",
                }
            )
        else:
            rows.append(
                {
                    "Escenario": name,
                    "λ": lam,
                    "μ preparación": mup,
                    "μ despacho": mud,
                    "ρ preparación": np.nan,
                    "ρ despacho": np.nan,
                    "W total teórico (min)": np.nan,
                    "Cumple umbral": "No estable",
                }
            )
    return pd.DataFrame(rows)


def make_recommendation(prep_metrics: dict, dispatch_metrics: dict, total_w_min: float, threshold_min: float) -> str:
    if prep_metrics["rho"] > dispatch_metrics["rho"]:
        bottleneck = "preparación"
        action = "aumentar la capacidad de cocina o reducir el tiempo promedio de preparación"
    else:
        bottleneck = "despacho"
        action = "incrementar repartidores o mejorar la asignación de pedidos"

    if total_w_min <= threshold_min:
        quality = (
            f"El tiempo promedio total teórico es {total_w_min:.2f} min y cumple el umbral de "
            f"{threshold_min:.2f} min."
        )
    else:
        quality = (
            f"El tiempo promedio total teórico es {total_w_min:.2f} min y supera el umbral de "
            f"{threshold_min:.2f} min."
        )

    return (
        f"El cuello de botella principal está en **{bottleneck}**, porque presenta mayor utilización relativa. "
        f"{quality} La acción más efectiva sería **{action}**."
    )


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("⚙️ Parámetros del sistema")

lmbda = st.sidebar.number_input("Tasa de llegada λ (pedidos/hora)", min_value=0.1, value=30.0, step=0.5)
mu_prep = st.sidebar.number_input("Tasa de preparación μ1 (pedidos/hora)", min_value=0.1, value=40.0, step=0.5)
mu_dispatch = st.sidebar.number_input("Tasa de despacho μ2 (pedidos/hora)", min_value=0.1, value=36.0, step=0.5)
n_orders = st.sidebar.slider("Número de pedidos a simular", min_value=100, max_value=5000, value=300, step=50)
critical_threshold_min = st.sidebar.number_input("Umbral máximo aceptable (min)", min_value=1.0, value=15.0, step=1.0)
seed = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)

st.sidebar.header("🔁 Escenario interactivo")
prep_factor = st.sidebar.slider("Multiplicador μ preparación", 0.50, 1.80, 1.00, 0.05)
dispatch_factor = st.sidebar.slider("Multiplicador μ despacho", 0.50, 1.80, 1.00, 0.05)

mu_prep_adj = mu_prep * prep_factor
mu_dispatch_adj = mu_dispatch * dispatch_factor

# =========================================================
# VALIDACIÓN Y CÁLCULO TEÓRICO
# =========================================================
try:
    validate_mm1(lmbda, mu_prep, "preparación")
    validate_mm1(lmbda, mu_dispatch, "despacho")
except Exception as e:
    st.error(str(e))
    st.stop()

prep = mm1_metrics(lmbda, mu_prep)
dispatch = mm1_metrics(lmbda, mu_dispatch)
total_time_theoretical_min = prep["w_min"] + dispatch["w_min"]

# =========================================================
# RESULTADOS TEÓRICOS
# =========================================================
st.subheader("1) Resultados teóricos por etapa")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Etapa de preparación")
    a1, a2, a3 = st.columns(3)
    a1.metric("ρ preparación", f"{prep['rho']:.2%}")
    a2.metric("P0 preparación", f"{prep['p0']:.4f}")
    a3.metric("Lq preparación", f"{prep['lq']:.4f}")

    a4, a5, a6 = st.columns(3)
    a4.metric("L preparación", f"{prep['l']:.4f}")
    a5.metric("Wq preparación (min)", f"{prep['wq_min']:.2f}")
    a6.metric("W preparación (min)", f"{prep['w_min']:.2f}")

with col2:
    st.markdown("### Etapa de despacho")
    b1, b2, b3 = st.columns(3)
    b1.metric("ρ despacho", f"{dispatch['rho']:.2%}")
    b2.metric("P0 despacho", f"{dispatch['p0']:.4f}")
    b3.metric("Lq despacho", f"{dispatch['lq']:.4f}")

    b4, b5, b6 = st.columns(3)
    b4.metric("L despacho", f"{dispatch['l']:.4f}")
    b5.metric("Wq despacho (min)", f"{dispatch['wq_min']:.2f}")
    b6.metric("W despacho (min)", f"{dispatch['w_min']:.2f}")

st.subheader("2) Tiempo promedio total del proceso")
c1, c2 = st.columns(2)
c1.metric("W total teórico (min)", f"{total_time_theoretical_min:.2f}")
c2.metric("Cumplimiento del umbral", "Sí" if total_time_theoretical_min <= critical_threshold_min else "No")

if total_time_theoretical_min <= critical_threshold_min:
    st.success("El sistema cumple el criterio promedio de calidad establecido.")
else:
    st.warning("El sistema no cumple el criterio promedio de calidad establecido.")

st.markdown(make_recommendation(prep, dispatch, total_time_theoretical_min, critical_threshold_min))

# =========================================================
# SIMULACIÓN
# =========================================================
st.subheader("3) Simulación de pedidos")
df_sim, sim_metrics = simulate_delivery_system(
    lmbda, mu_prep, mu_dispatch, int(n_orders), critical_threshold_min, int(seed)
)

comparison_table = pd.DataFrame(
    [
        {
            "Métrica": "Espera promedio preparación (min)",
            "Teórico": prep["wq_min"],
            "Simulado": sim_metrics["espera_prep_prom_min"],
        },
        {
            "Métrica": "Espera promedio despacho (min)",
            "Teórico": dispatch["wq_min"],
            "Simulado": sim_metrics["espera_dispatch_prom_min"],
        },
        {
            "Métrica": "Tiempo total promedio (min)",
            "Teórico": total_time_theoretical_min,
            "Simulado": sim_metrics["tiempo_total_prom_min"],
        },
        {
            "Métrica": "Utilización preparación",
            "Teórico": prep["rho"],
            "Simulado": sim_metrics["util_prep"],
        },
        {
            "Métrica": "Utilización despacho",
            "Teórico": dispatch["rho"],
            "Simulado": sim_metrics["util_dispatch"],
        },
    ]
)
comparison_table["Error absoluto"] = (comparison_table["Teórico"] - comparison_table["Simulado"]).abs()

st.dataframe(comparison_table, use_container_width=True)

m1, m2, m3 = st.columns(3)
m1.metric("Espera prom. preparación (sim) min", f"{sim_metrics['espera_prep_prom_min']:.2f}")
m2.metric("Espera prom. despacho (sim) min", f"{sim_metrics['espera_dispatch_prom_min']:.2f}")
m3.metric("Tiempo total prom. (sim) min", f"{sim_metrics['tiempo_total_prom_min']:.2f}")

m4, m5, m6 = st.columns(3)
m4.metric("% pedidos críticos", f"{sim_metrics['porcentaje_criticos']:.2%}")
m5.metric("Utilización prep. (sim)", f"{sim_metrics['util_prep']:.2%}")
m6.metric("Utilización despacho (sim)", f"{sim_metrics['util_dispatch']:.2%}")

# =========================================================
# VISUALIZACIONES
# =========================================================
st.subheader("4) Visualizaciones obligatorias")

df_plot = df_sim.copy()
for col in df_plot.columns:
    if "(h)" in col:
        df_plot[col.replace("(h)", "(min)")] = df_plot[col] * 60

fig_hist = px.histogram(
    df_plot,
    x="Tiempo total pedido (min)",
    nbins=30,
    title="Distribución de tiempos totales del pedido",
)
st.plotly_chart(fig_hist, use_container_width=True)

util_df = pd.DataFrame(
    {
        "Recurso": ["Preparación", "Despacho"],
        "Utilización": [sim_metrics["util_prep"], sim_metrics["util_dispatch"]],
    }
)
fig_util = px.bar(
    util_df,
    x="Recurso",
    y="Utilización",
    title="Utilización aproximada por recurso",
    text_auto=".2%",
)
st.plotly_chart(fig_util, use_container_width=True)

wait_df = df_plot[["Pedido", "Espera preparación (min)", "Espera despacho (min)"]].melt(
    id_vars="Pedido",
    var_name="Tipo de espera",
    value_name="Minutos",
)
fig_wait = px.line(
    wait_df,
    x="Pedido",
    y="Minutos",
    color="Tipo de espera",
    title="Tiempos de espera por pedido",
)
st.plotly_chart(fig_wait, use_container_width=True)

fig_indicator = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=sim_metrics["porcentaje_criticos"] * 100,
        title={"text": "% de pedidos críticos"},
        gauge={"axis": {"range": [0, 100]}},
    )
)
st.plotly_chart(fig_indicator, use_container_width=True)

# =========================================================
# TABLA DE EVENTOS
# =========================================================
st.subheader("5) Tabla de simulación de eventos")
display_df = df_plot[
    [
        "Pedido",
        "Tiempo entre llegadas (min)",
        "Instante de llegada (min)",
        "Tiempo preparación (min)",
        "Inicio preparación (min)",
        "Fin preparación (min)",
        "Espera preparación (min)",
        "Tiempo despacho (min)",
        "Inicio despacho (min)",
        "Fin despacho (min)",
        "Espera despacho (min)",
        "Tiempo total pedido (min)",
    ]
].round(3)

st.dataframe(display_df, use_container_width=True)

# =========================================================
# ESCENARIOS
# =========================================================
st.subheader("6) Comparación de escenarios")
scenario_df = compare_scenarios(lmbda, mu_prep, mu_dispatch, critical_threshold_min)
st.dataframe(scenario_df, use_container_width=True)

fig_scen = px.bar(
    scenario_df,
    x="Escenario",
    y="W total teórico (min)",
    title="Tiempo total teórico por escenario",
    text_auto=".2f",
)
st.plotly_chart(fig_scen, use_container_width=True)

st.subheader("7) Escenario interactivo")
if lmbda < mu_prep_adj and lmbda < mu_dispatch_adj:
    prep_adj = mm1_metrics(lmbda, mu_prep_adj)
    dispatch_adj = mm1_metrics(lmbda, mu_dispatch_adj)
    total_adj = prep_adj["w_min"] + dispatch_adj["w_min"]

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("μ preparación ajustada", f"{mu_prep_adj:.2f}")
    d2.metric("μ despacho ajustada", f"{mu_dispatch_adj:.2f}")
    d3.metric("W total ajustado (min)", f"{total_adj:.2f}")
    d4.metric("Cumple umbral", "Sí" if total_adj <= critical_threshold_min else "No")

    st.markdown(make_recommendation(prep_adj, dispatch_adj, total_adj, critical_threshold_min))
else:
    st.error("El escenario ajustado no es estable. Debe cumplirse λ < μ en ambas etapas.")

# =========================================================
# CONCLUSIÓN AUTOMÁTICA
# =========================================================
st.subheader("8) Conclusión ejecutiva automática")

if sim_metrics["util_prep"] > sim_metrics["util_dispatch"]:
    bottleneck_sim = "preparación"
else:
    bottleneck_sim = "despacho"

if sim_metrics["porcentaje_criticos"] <= 0.10:
    risk_text = "bajo"
elif sim_metrics["porcentaje_criticos"] <= 0.25:
    risk_text = "moderado"
else:
    risk_text = "alto"

st.markdown(
    f"""
**Resumen final**

- Tasa de llegada: **{lmbda:.2f} pedidos/hora**
- Tasa de preparación: **{mu_prep:.2f} pedidos/hora**
- Tasa de despacho: **{mu_dispatch:.2f} pedidos/hora**
- Tiempo total promedio teórico: **{total_time_theoretical_min:.2f} min**
- Tiempo total promedio simulado: **{sim_metrics['tiempo_total_prom_min']:.2f} min**
- Porcentaje de pedidos críticos: **{sim_metrics['porcentaje_criticos']:.2%}**
- Cuello de botella simulado: **{bottleneck_sim}**
- Nivel de riesgo operativo: **{risk_text}**

**Recomendación:** Priorizar mejoras en **{bottleneck_sim}**. Si el objetivo es reducir pedidos críticos, la medida con
mayor impacto es aumentar la capacidad de esa etapa o rediseñar la asignación operativa.
"""
)

with st.expander("Ver fórmulas utilizadas"):
    st.markdown(
        r"""
Para cada etapa modelada como **M/M/1**:

- \( \rho = \lambda / \mu \)
- \( P_0 = 1 - \rho \)
- \( L_q = \rho^2 / (1-\rho) \)
- \( L = \rho / (1-\rho) \)
- \( W_q = L_q / \lambda \)
- \( W = L / \lambda \)

Para el proceso secuencial:
- **Tiempo total promedio teórico** = \( W_{prep} + W_{despacho} \)
"""
    )

st.caption("Aplicación lista para GitHub y Streamlit Cloud.")