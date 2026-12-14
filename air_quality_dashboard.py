from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import aqi
import models

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "air_quality_data.csv")

st.set_page_config(page_title="India Air Quality Dashboard", page_icon="🌫️", layout="wide")
px.defaults.template = "plotly_white"
CAT_ORDERS = {"category": aqi.CATEGORY_ORDER}

st.markdown(
    """
    <style>
    .block-container {padding-top: 3.2rem; padding-bottom: 2rem;}
    .hero {
        background: linear-gradient(120deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        color: #fff; border-radius: 16px; padding: 1.6rem 2rem; margin-bottom: 1.2rem;
    }
    .hero h1 {color: #fff; font-size: 2.1rem; margin: 0 0 .3rem 0; padding: 0;}
    .hero p {color: #d6e4ea; margin: 0; font-size: 1.02rem;}
    .hero .chips {margin-top: .9rem;}
    .chip {
        display: inline-block; background: rgba(255,255,255,.14); color: #fff;
        border-radius: 999px; padding: .2rem .8rem; margin: 0 .4rem .3rem 0; font-size: .85rem;
    }
    .kpi {
        background: #fff; border: 1px solid #e6eaef; border-left: 6px solid var(--accent, #2c5364);
        border-radius: 12px; padding: .9rem 1.1rem; height: 100%;
        box-shadow: 0 1px 3px rgba(16,24,40,.06);
    }
    .kpi .label {color: #5b6b7a; font-size: .8rem; text-transform: uppercase; letter-spacing: .04em;}
    .kpi .value {color: #102a43; font-size: 1.7rem; font-weight: 700; line-height: 1.25;}
    .kpi .sub {color: #5b6b7a; font-size: .85rem;}
    .finding {
        background: #f6f9fb; border-radius: 10px; padding: .7rem 1rem; margin-bottom: .5rem;
        border-left: 4px solid #2c5364;
    }
    .advice {border-radius: 12px; padding: 1rem 1.2rem; margin-top: .5rem; border: 1px solid #e6eaef;}
    .legend-dot {display:inline-block; width:.8rem; height:.8rem; border-radius:50%; margin-right:.35rem; vertical-align:middle;}
    .stTabs [data-baseweb="tab-list"] {gap: .3rem;}
    .stTabs [data-baseweb="tab"] {padding: .5rem 1rem; border-radius: 8px 8px 0 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, sub: str = "", accent: str = "#2c5364") -> str:
    return (f'<div class="kpi" style="--accent:{accent}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def category_color(value: float) -> str:
    return aqi.CATEGORY_COLORS.get(aqi.categorize(value), "#2c5364")


@st.cache_data
def load_readings(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df["state"] = (df["state"].str.replace("_", " ", regex=False)
                   .replace({"TamilNadu": "Tamil Nadu", "Jammu and Kashmir": "Jammu & Kashmir"}))
    df["last_update"] = pd.to_datetime(df["last_update"], format="%d-%m-%Y %H:%M:%S")
    latest = df.groupby("station")["last_update"].transform("max")
    return df[df["last_update"] == latest].reset_index(drop=True)


@st.cache_data
def build_stations(readings: pd.DataFrame) -> pd.DataFrame:
    return aqi.station_aqi(readings)


@st.cache_data
def run_ml(readings: pd.DataFrame) -> tuple[dict, dict]:
    wide = models.station_matrix(readings.dropna(subset=["pollutant_avg"]))
    return models.pm25_estimation(wide), models.cluster_stations(wide)


if not os.path.exists(DATA_PATH):
    st.error("❌ File `air_quality_data.csv` not found next to the app.")
    st.stop()

readings_all = load_readings(DATA_PATH)
stations_all = build_stations(readings_all)
snapshot = readings_all["last_update"].max()

with st.sidebar:
    st.markdown("## 🌫️ Air Quality India")
    st.caption(f"CPCB snapshot · {snapshot:%d %b %Y, %H:%M} IST")
    st.divider()
    st.markdown("#### Filters")
    states = sorted(stations_all["state"].unique())
    sel_states = st.multiselect("States", states, placeholder="All states")
    sel_cats = st.multiselect("AQI category", aqi.CATEGORY_ORDER, placeholder="All categories")
    only_valid = st.toggle("Only CPCB-valid AQI", value=True,
                           help="CPCB publishes a station AQI only when at least 3 pollutants are "
                                "reported and one of them is PM2.5 or PM10.")
    st.divider()
    st.markdown("#### AQI scale")
    st.markdown("".join(
        f'<div><span class="legend-dot" style="background:{c.color}"></span>'
        f'<b>{c.name}</b> <span style="color:#5b6b7a">{c.low}–{c.high}</span></div>'
        for c in aqi.CATEGORIES), unsafe_allow_html=True)
    st.divider()
    st.caption("Data: Central Pollution Control Board real-time feed (data.gov.in). "
               "Values are pollutant sub-indices on the National AQI scale.")

stations = stations_all
if sel_states:
    stations = stations[stations["state"].isin(sel_states)]
if sel_cats:
    stations = stations[stations["category"].isin(sel_cats)]
if only_valid:
    stations = stations[stations["aqi_valid"]]
readings = readings_all[readings_all["station"].isin(stations["station"])]

st.markdown(
    f"""
    <div class="hero">
      <h1>🌫️ India Air Quality Dashboard</h1>
      <p>National Air Quality Index for every monitoring station, computed with CPCB's rules
      from the live pollutant feed, with spatial, statistical and machine-learning analysis.</p>
      <div class="chips">
        <span class="chip">📅 {snapshot:%d %B %Y, %H:%M} IST</span>
        <span class="chip">📡 {stations_all['station'].nunique()} stations</span>
        <span class="chip">🏙️ {stations_all['city'].nunique()} cities</span>
        <span class="chip">🗺️ {stations_all['state'].nunique()} states &amp; UTs</span>
        <span class="chip">🧪 {readings_all['pollutant_id'].nunique()} pollutants</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if stations.empty:
    st.warning("No stations match the current filters. Clear a filter in the sidebar to see data.")
    st.stop()

median_aqi = stations["aqi"].median()
worst = stations.loc[stations["aqi"].idxmax()]
healthy_share = stations["category"].isin(["Good", "Satisfactory"]).mean()
top_pollutant = stations["prominent_pollutant"].value_counts()

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(kpi_card("Stations shown", f"{len(stations)}",
                     f"in {stations['city'].nunique()} cities"), unsafe_allow_html=True)
k2.markdown(kpi_card("Median AQI", f"{median_aqi:.0f}", aqi.categorize(median_aqi),
                     category_color(median_aqi)), unsafe_allow_html=True)
k3.markdown(kpi_card("Worst station", f"{worst['aqi']:.0f}",
                     f"{worst['city']} · {worst['prominent_pollutant']}",
                     category_color(worst["aqi"])), unsafe_allow_html=True)
k4.markdown(kpi_card("Good or Satisfactory", f"{healthy_share:.0%}", "of stations",
                     aqi.CATEGORY_COLORS["Satisfactory"]), unsafe_allow_html=True)
k5.markdown(kpi_card("Top prominent pollutant", top_pollutant.index[0],
                     f"at {top_pollutant.iloc[0] / len(stations):.0%} of stations"),
            unsafe_allow_html=True)
st.write("")

tab_map, tab_overview, tab_geo, tab_pol, tab_station, tab_ml, tab_data = st.tabs(
    ["🗺️ Map", "📊 Overview", "🏙️ States & Cities", "🧪 Pollutants",
     "📍 Station Explorer", "🤖 ML Insights", "📄 Data"])

with tab_map:
    st.markdown("#### Station AQI across India")
    st.caption("Each dot is a monitoring station, coloured by CPCB category and sized by AQI. "
               "Hover for details; scroll to zoom.")
    fig = px.scatter_map(
        stations, lat="latitude", lon="longitude", color="category", size="aqi", size_max=18,
        color_discrete_map=aqi.CATEGORY_COLORS, category_orders=CAT_ORDERS,
        hover_name="station",
        hover_data={"city": True, "state": True, "aqi": ":.0f", "prominent_pollutant": True,
                    "latitude": False, "longitude": False, "category": False},
        zoom=3.7, center={"lat": 22.5, "lon": 80.5}, height=640, map_style="carto-positron")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(title="", orientation="h", y=1.02, x=0))
    st.plotly_chart(fig, width="stretch")

with tab_overview:
    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("#### Key findings")
        city_med = stations.groupby(["city", "state"])["aqi"].median().sort_values()
        state_med = (stations.groupby("state").filter(lambda g: len(g) >= 3)
                     .groupby("state")["aqi"].median().sort_values())
        bad = stations[stations["aqi"] > 200]
        prom_share = top_pollutant.iloc[0] / len(stations)
        findings = [
            f"<b>{healthy_share:.0%}</b> of stations report <i>Good</i> or <i>Satisfactory</i> air; "
            f"the median station AQI is <b>{median_aqi:.0f}</b>.",
            (f"<b>{top_pollutant.index[0]}</b> is the prominent pollutant at <b>{prom_share:.0%}</b> "
             "of stations: particulate matter drives most of the AQI."
             if top_pollutant.index[0] in aqi.PARTICULATES else
             f"<b>{top_pollutant.index[0]}</b> is the most common prominent pollutant "
             f"({prom_share:.0%} of stations)."),
            f"Most polluted city: <b>{city_med.index[-1][0]}, {city_med.index[-1][1]}</b> "
            f"(median AQI {city_med.iloc[-1]:.0f}).",
        ]
        if not state_med.empty:
            findings.append(f"Cleanest state with 3+ stations: <b>{state_med.index[0]}</b> "
                            f"(median AQI {state_med.iloc[0]:.0f}).")
        findings.append(
            f"<b>{len(bad)}</b> station(s) are <i>Poor</i> or worse" +
            (f", in {', '.join(sorted(bad['state'].unique()))}." if len(bad) else "."))
        st.markdown("".join(f'<div class="finding">{f}</div>' for f in findings),
                    unsafe_allow_html=True)
        st.caption("Findings update with the sidebar filters.")

    with right:
        counts = (stations["category"].value_counts().reindex(aqi.CATEGORY_ORDER).fillna(0)
                  .rename_axis("category").reset_index(name="stations"))
        counts = counts[counts["stations"] > 0]
        fig = px.pie(counts, names="category", values="stations", hole=0.55,
                     color="category", color_discrete_map=aqi.CATEGORY_COLORS,
                     category_orders=CAT_ORDERS, title="Stations by AQI category")
        fig.update_traces(textinfo="percent", textposition="inside", sort=False,
                          insidetextorientation="horizontal")
        fig.update_layout(uniformtext_minsize=11, uniformtext_mode="hide")
        fig.update_layout(height=380, legend=dict(orientation="v"))
        st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(stations, x="aqi", color="category", nbins=40,
                           color_discrete_map=aqi.CATEGORY_COLORS, category_orders=CAT_ORDERS,
                           title="Distribution of station AQI",
                           labels={"aqi": "AQI", "count": "Stations"})
        fig.update_layout(bargap=0.05, legend_title="", height=380, yaxis_title="Stations")
        st.plotly_chart(fig, width="stretch")
    with c2:
        prom = (stations.groupby(["prominent_pollutant", "category"], observed=True).size()
                .reset_index(name="stations"))
        order = top_pollutant.index.tolist()
        fig = px.bar(prom, x="stations", y="prominent_pollutant", color="category", orientation="h",
                     color_discrete_map=aqi.CATEGORY_COLORS,
                     category_orders={**CAT_ORDERS, "prominent_pollutant": order},
                     title="Which pollutant sets the AQI?",
                     labels={"prominent_pollutant": "", "stations": "Stations"})
        fig.update_layout(legend_title="", height=380)
        st.plotly_chart(fig, width="stretch")

with tab_geo:
    state_stats = (stations.groupby("state")
                   .agg(median_aqi=("aqi", "median"), max_aqi=("aqi", "max"),
                        stations=("station", "count"), cities=("city", "nunique"))
                   .sort_values("median_aqi").reset_index())
    state_stats["category"] = state_stats["median_aqi"].map(aqi.categorize)
    fig = px.bar(state_stats, x="median_aqi", y="state", orientation="h", color="category",
                 color_discrete_map=aqi.CATEGORY_COLORS, category_orders=CAT_ORDERS,
                 hover_data={"stations": True, "cities": True, "max_aqi": ":.0f"},
                 title="States ranked by median station AQI",
                 labels={"median_aqi": "Median AQI", "state": ""})
    fig.update_layout(height=max(420, 24 * len(state_stats)), legend_title="")
    st.plotly_chart(fig, width="stretch")

    city_stats = (stations.groupby(["state", "city"])
                  .agg(median_aqi=("aqi", "median"), stations=("station", "count"))
                  .reset_index())
    c1, c2 = st.columns(2)
    for col, title, data in [
        (c1, "🔺 10 most polluted cities", city_stats.nlargest(10, "median_aqi")),
        (c2, "🌿 10 cleanest cities", city_stats.nsmallest(10, "median_aqi")),
    ]:
        data = data.assign(category=data["median_aqi"].map(aqi.categorize),
                           label=data["city"] + ", " + data["state"])
        fig = px.bar(data.sort_values("median_aqi"), x="median_aqi", y="label", orientation="h",
                     color="category", color_discrete_map=aqi.CATEGORY_COLORS,
                     category_orders=CAT_ORDERS, text="median_aqi", title=title,
                     labels={"median_aqi": "Median AQI", "label": ""})
        fig.update_traces(texttemplate="%{text:.0f}", textposition="outside", cliponaxis=False)
        fig.update_layout(height=420, showlegend=False, margin=dict(r=40))
        col.plotly_chart(fig, width="stretch")

    st.markdown("#### Monitoring coverage")
    st.caption("Box size = number of stations; colour = mean AQI. Click a state to zoom in.")
    tree = stations.assign(country="India", n=1)
    fig = px.treemap(tree, path=["country", "state", "city"], values="n", color="aqi",
                     color_continuous_scale=[[0, "#00B050"], [0.1, "#92D050"], [0.25, "#E6C700"],
                                             [0.45, "#FF9900"], [0.7, "#FF0000"], [1, "#C00000"]],
                     range_color=[0, 400], hover_data={"aqi": ":.0f"})
    fig.update_layout(height=520, margin=dict(t=10, l=0, r=0, b=0),
                      coloraxis_colorbar=dict(title="AQI"))
    st.plotly_chart(fig, width="stretch")

with tab_pol:
    pol = readings.dropna(subset=["pollutant_avg"])
    order = pol.groupby("pollutant_id")["pollutant_avg"].median().sort_values(ascending=False).index
    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig = px.box(pol, x="pollutant_id", y="pollutant_avg", color="pollutant_id", points="outliers",
                     category_orders={"pollutant_id": list(order)},
                     hover_data=["station", "city"], title="Sub-index distribution by pollutant",
                     labels={"pollutant_id": "", "pollutant_avg": "Sub-index"})
        fig.add_hline(y=100, line_dash="dot", line_color="#FF9900",
                      annotation_text="Satisfactory limit (100)", annotation_position="top left")
        fig.update_layout(showlegend=False, height=430)
        st.plotly_chart(fig, width="stretch")
    with c2:
        exceed = (pol.assign(over=pol["pollutant_avg"] > 100).groupby("pollutant_id")["over"]
                  .mean().sort_values().reset_index())
        fig = px.bar(exceed, x="over", y="pollutant_id", orientation="h", text="over",
                     title="Share of stations above 100", color="over",
                     color_continuous_scale=["#92D050", "#E6C700", "#FF9900", "#FF0000"],
                     labels={"over": "Share of stations", "pollutant_id": ""})
        fig.update_traces(texttemplate="%{text:.0%}", textposition="outside", cliponaxis=False)
        fig.update_layout(xaxis_tickformat=".0%", coloraxis_showscale=False, height=430,
                          margin=dict(r=40))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### How pollutants move together")
    wide = pol.pivot_table(index="station", columns="pollutant_id", values="pollutant_avg")
    corr = wide.corr(min_periods=20).dropna(how="all").dropna(axis=1, how="all")
    if corr.shape[0] < 2:
        st.info("Not enough overlapping readings to compute correlations for this selection.")
    else:
        c1, c2 = st.columns([1, 1])
        with c1:
            fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f",
                            title="Correlation across stations (Pearson)",
                            labels={"x": "", "y": "", "color": "r"})
            fig.update_layout(height=440)
            st.plotly_chart(fig, width="stretch")
        with c2:
            pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
                     .sort_values(ascending=False))
            a, b = pairs.index[0]
            pair_df = wide[[a, b]].dropna()
            fig = px.scatter(pair_df, x=a, y=b, opacity=0.6, hover_name=pair_df.index,
                             title=f"Strongest pair: {a} vs {b} (r = {pairs.iloc[0]:.2f})")
            slope, intercept = np.polyfit(pair_df[a], pair_df[b], 1)
            xs = np.linspace(pair_df[a].min(), pair_df[a].max(), 50)
            fig.add_scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Linear fit",
                            line=dict(color="#C00000", width=2))
            fig.update_layout(height=440, showlegend=False)
            st.plotly_chart(fig, width="stretch")

with tab_station:
    c1, c2, c3 = st.columns(3)
    state_opts = sorted(stations["state"].unique())
    st_state = c1.selectbox("State", state_opts,
                            index=state_opts.index("Delhi") if "Delhi" in state_opts else 0)
    in_state = stations[stations["state"] == st_state]
    st_city = c2.selectbox("City", sorted(in_state["city"].unique()))
    in_city = in_state[in_state["city"] == st_city].sort_values("aqi", ascending=False)
    st_name = c3.selectbox("Station", in_city["station"].tolist())

    row = stations[stations["station"] == st_name].iloc[0]
    cat = aqi.CATEGORY_BY_NAME[row["category"]]
    sr = readings[readings["station"] == st_name].dropna(subset=["pollutant_avg"])

    g_col, b_col = st.columns([1, 1.4])
    with g_col:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=row["aqi"],
            number={"font": {"size": 54, "color": cat.color}},
            title={"text": f"<b>{cat.name}</b><br><span style='font-size:.8em;color:#5b6b7a'>"
                           f"Prominent: {row['prominent_pollutant']}</span>"},
            gauge={"axis": {"range": [0, 500], "tickvals": [0, 50, 100, 200, 300, 400, 500]},
                   "bar": {"color": "#102a43", "thickness": 0.25},
                   "steps": [{"range": [c.low, c.high], "color": c.color} for c in aqi.CATEGORIES]}))
        gauge.update_layout(height=320, margin=dict(t=80, b=10, l=30, r=30))
        st.plotly_chart(gauge, width="stretch")
        st.markdown(
            f'<div class="advice" style="background:{cat.color}22;border-left:6px solid {cat.color}">'
            f"<b>Health impact:</b> {cat.health_impact}</div>", unsafe_allow_html=True)
        if not row["aqi_valid"]:
            st.warning("This station reports too few pollutants (or no PM2.5/PM10) for an "
                       "official CPCB AQI; the value shown is indicative.")
        rank = int((stations["aqi"] > row["aqi"]).sum()) + 1
        st.caption(f"Ranked #{rank} most polluted of {len(stations)} stations shown · "
                   f"{row['n_pollutants']} pollutants reported · "
                   f"updated {row['last_update']:%d %b %Y, %H:%M}")
    with b_col:
        sr = sr.sort_values("pollutant_avg", ascending=False)
        bar = go.Figure(go.Bar(
            x=sr["pollutant_id"], y=sr["pollutant_avg"],
            marker_color=[category_color(v) for v in sr["pollutant_avg"]],
            error_y=dict(type="data", symmetric=False,
                         array=sr["pollutant_max"] - sr["pollutant_avg"],
                         arrayminus=sr["pollutant_avg"] - sr["pollutant_min"], color="#5b6b7a"),
            hovertemplate="%{x}: %{y:.0f}<extra></extra>"))
        bar.update_layout(title="Pollutant sub-indices (bars: average, whiskers: min–max)",
                          yaxis_title="Sub-index", height=420)
        st.plotly_chart(bar, width="stretch")

    if len(in_city) > 1:
        st.markdown(f"##### Other stations in {st_city}")
        st.dataframe(in_city[["station", "aqi", "category", "prominent_pollutant", "n_pollutants"]],
                     hide_index=True, width="stretch",
                     column_config={"station": "Station", "aqi": st.column_config.NumberColumn("AQI", format="%d"),
                                    "category": "Category", "prominent_pollutant": "Prominent pollutant",
                                    "n_pollutants": "Pollutants"})

with tab_ml:
    with st.spinner("Training models..."):
        pm, clus = run_ml(readings_all)
    st.caption("Models use all stations (sidebar filters don't apply) so results stay comparable.")

    st.markdown("### 1 · Estimating PM2.5 where it isn't measured")
    st.markdown(
        f"PM2.5 is the most harmful pollutant, but not every station measures it. Can we estimate a "
        f"station's PM2.5 sub-index from its **other pollutants and its location**? "
        f"Three models are compared with **5-fold cross-validation** on {pm['n_stations']} stations, "
        f"so every score comes from stations the model never saw during training.")
    scores = pm["scores"].copy()
    m1, m2, m3 = st.columns(3)
    best = scores.set_index("Model").loc[pm["best_model"]]
    base = scores.iloc[0]
    m1.markdown(kpi_card("Best model", pm["best_model"], ""), unsafe_allow_html=True)
    m2.markdown(kpi_card("Cross-validated R²", f"{best['R²']:.2f}",
                         f"baseline {round(base['R²'], 2) + 0.0:.2f} (no skill)"), unsafe_allow_html=True)
    m3.markdown(kpi_card("Mean absolute error", f"{best['MAE (AQI points)']:.1f}",
                         f"vs {base['MAE (AQI points)']:.1f} for baseline "
                         f"({1 - best['MAE (AQI points)'] / base['MAE (AQI points)']:.0%} better)"),
                unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        df_pred = pd.DataFrame({"Actual PM2.5": pm["actual"], "Predicted PM2.5": pm["predicted"],
                                "station": pm["stations"]})
        fig = px.scatter(df_pred, x="Actual PM2.5", y="Predicted PM2.5", hover_name="station",
                         opacity=0.65, title=f"Actual vs predicted ({pm['best_model']})")
        lim = [0, float(max(df_pred["Actual PM2.5"].max(), df_pred["Predicted PM2.5"].max())) * 1.05]
        fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="#5b6b7a"),
                        name="Perfect prediction")
        fig.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with c2:
        imp = pm["importances"].reset_index()
        imp.columns = ["feature", "importance"]
        fig = px.bar(imp, x="importance", y="feature", orientation="h",
                     title="What the random forest relies on", labels={"feature": ""},
                     color="importance", color_continuous_scale="Teal")
        fig.update_layout(height=420, coloraxis_showscale=False, xaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
    st.dataframe(scores.style.format({"R²": "{:.3f}", "MAE (AQI points)": "{:.1f}"})
                 .highlight_max(subset=["R²"], color="#d4f0dc")
                 .highlight_min(subset=["MAE (AQI points)"], color="#d4f0dc"),
                 hide_index=True, width="stretch")
    st.info(
        "**Reading the result:** PM10 is by far the strongest signal (both are particulate matter), "
        "and longitude adds a regional effect. "
        f"An R² of {best['R²']:.2f} means other pollutants explain only about {best['R²']:.0%} of the "
        "variation in PM2.5: useful for a rough estimate, not a replacement for a real sensor.")

    st.markdown("### 2 · Grouping stations by pollution fingerprint")
    st.markdown(
        "**K-Means** clusters stations on their standardised pollutant profiles. **PCA** projects "
        f"the 7 pollutant dimensions to 2 for display (these two axes keep "
        f"{clus['explained_variance']:.0%} of the variation).")
    cs = clus["stations"]
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = px.scatter(cs, x="pc1", y="pc2", color="cluster", hover_name="station",
                         hover_data={"city": True, "pc1": False, "pc2": False},
                         title="Stations in PCA space", opacity=0.75,
                         labels={"pc1": "Principal component 1", "pc2": "Principal component 2"},
                         color_discrete_sequence=px.colors.qualitative.Bold)
        fig.update_layout(height=430, legend=dict(title="", orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.imshow(clus["profile"], text_auto=".0f", aspect="auto",
                        color_continuous_scale="YlOrRd", title="Average sub-index per cluster",
                        labels={"color": "Sub-index", "x": "", "y": ""})
        fig.update_layout(height=430)
        st.plotly_chart(fig, width="stretch")
    fig = px.scatter_map(cs, lat="latitude", lon="longitude", color="cluster", hover_name="station",
                         zoom=3.5, center={"lat": 22.5, "lon": 80.5}, height=480,
                         map_style="carto-positron",
                         color_discrete_sequence=px.colors.qualitative.Bold)
    fig.update_traces(marker=dict(size=9))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(title="", orientation="h", y=1.02))
    st.plotly_chart(fig, width="stretch")

with tab_data:
    raw_rows = len(readings_all)
    missing = readings_all["pollutant_avg"].isna().sum()
    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(kpi_card("Pollutant readings", f"{raw_rows:,}"), unsafe_allow_html=True)
    d2.markdown(kpi_card("Missing readings", f"{missing}", f"{missing / raw_rows:.1%} of rows",
                         "#FF9900"), unsafe_allow_html=True)
    d3.markdown(kpi_card("Stations with valid AQI", f"{stations_all['aqi_valid'].sum()}",
                         f"of {len(stations_all)} with any reading", "#00B050"),
                unsafe_allow_html=True)
    d4.markdown(kpi_card("Avg pollutants / station", f"{stations_all['n_pollutants'].mean():.1f}",
                         "of 7 possible"), unsafe_allow_html=True)
    st.write("")

    st.markdown("#### Station AQI table")
    table = stations[["state", "city", "station", "aqi", "category", "prominent_pollutant",
                      "n_pollutants", "aqi_valid"]].sort_values("aqi", ascending=False)
    st.dataframe(
        table, hide_index=True, width="stretch", height=420,
        column_config={
            "aqi": st.column_config.ProgressColumn("AQI", format="%d", min_value=0, max_value=500),
            "category": "Category", "prominent_pollutant": "Prominent pollutant",
            "n_pollutants": "Pollutants", "aqi_valid": "CPCB-valid",
            "state": "State", "city": "City", "station": "Station"})
    b1, b2 = st.columns(2)
    b1.download_button("⬇️ Download station AQI (CSV)", table.to_csv(index=False).encode(),
                       "station_aqi.csv", "text/csv", width="stretch")
    b2.download_button("⬇️ Download pollutant readings (CSV)", readings.to_csv(index=False).encode(),
                       "pollutant_readings.csv", "text/csv", width="stretch")

    with st.expander("Methodology"):
        st.markdown(
            """
- **Source:** CPCB's real-time air quality feed published on data.gov.in. Each row is one
  pollutant at one station, with min / max / average **sub-index** on the National AQI scale.
- **Station AQI:** the highest pollutant sub-index; that pollutant is the *prominent pollutant*.
- **Validity:** CPCB requires at least 3 pollutants, including PM2.5 or PM10. Stations failing
  this are hidden by default (toggle in the sidebar).
- **Categories:** Good (0–50), Satisfactory (51–100), Moderate (101–200), Poor (201–300),
  Very Poor (301–400), Severe (401–500).
- **Snapshot:** if the file holds several timestamps, each station's latest reading is used.
            """)

st.divider()
st.caption("Built with Streamlit, Plotly and scikit-learn · AQI methodology: Central Pollution "
           "Control Board, Government of India.")
