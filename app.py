"""SeismoKG: Earthquake Pattern Mining in Central Asia
Run: streamlit run app.py
Needs in the same folder: seismo.db, strong_quake_model.joblib, zones_model.joblib
"""
import sqlite3
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="SeismoKG", page_icon="🌍", layout="wide")

BISHKEK = (42.87, 74.59)


@st.cache_data
def load_events():
    conn = sqlite3.connect("seismo.db")
    df = pd.read_sql("SELECT * FROM events", conn)
    conn.close()
    df["t"] = pd.to_datetime(df["time"])
    df["strong"] = (df["mag"] >= 4.5).astype(int)
    return df


@st.cache_resource
def load_models():
    model = joblib.load("strong_quake_model.joblib")
    zones = joblib.load("zones_model.joblib")
    return model, zones


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def history_features(df, lat, lon, now):
    """Same features as in the notebook: events within 100 km over the 5 years before `now`."""
    past = df[(df["t"] < now) & (df["t"] >= now - timedelta(days=5 * 365))]
    d = distance_km(lat, lon, past["latitude"].values, past["longitude"].values)
    near = past[d <= 100]
    return {
        "past_count_100km": len(near),
        "past_strong_share": near["strong"].mean() if len(near) else 0.0,
        "past_max_mag": near["mag"].max() if len(near) else 0.0,
    }


df = load_events()
model, zones = load_models()

st.title("🌍 SeismoKG: сейсмические зоны Центральной Азии")
st.caption("Данные: USGS (основной каталог) + EMSC (проверка). Период модели: 2013–2026.")

tab_map, tab_risk, tab_stats = st.tabs(["🗺️ Карта", "⚠️ Оценка риска точки", "📊 Статистика зон"])

# ---------- Tab 1: map ----------
with tab_map:
    c1, c2, c3 = st.columns(3)
    years = c1.slider("Годы", int(df["year"].min()), int(df["year"].max()), (2013, int(df["year"].max())))
    min_mag = c2.slider("Минимальная магнитуда", 2.5, 7.5, 4.0, 0.1)
    zone_list = sorted(df["zone"].dropna().unique())
    chosen = c3.multiselect("Зоны", zone_list, default=zone_list)

    view = df[(df["year"].between(*years)) & (df["mag"] >= min_mag)]
    view = view[view["zone"].isin(chosen) | view["zone"].isna()].copy()
    # Zones exist only for the model period, so older events get their own label
    view["zone"] = view["zone"].fillna("Без зоны (до 2013)")
    st.write(f"Событий на карте: **{len(view)}**")

    fig = px.scatter_map(
        view, lat="latitude", lon="longitude", color="zone", size="mag", size_max=12,
        hover_data={"time": True, "mag": True, "depth": True, "place": True},
        zoom=4, center={"lat": 39.5, "lon": 73.5}, height=600,
    )
    fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")

# ---------- Tab 2: risk of a point ----------
with tab_risk:
    st.info(
        "Модель **не предсказывает время землетрясения**. Она оценивает, насколько сильные "
        "события (M ≥ 4.5) типичны для толчка в этой точке и на этой глубине, по истории района."
    )
    c1, c2, c3 = st.columns(3)
    lat = c1.number_input("Широта", 35.0, 45.0, BISHKEK[0], 0.1)
    lon = c2.number_input("Долгота", 66.0, 81.0, BISHKEK[1], 0.1)
    depth = c3.number_input("Глубина, км", 0.0, 300.0, 15.0, 5.0)

    if st.button("Оценить"):
        zone_id = int(zones["kmeans"].predict(zones["scaler"].transform(
            pd.DataFrame([[lat, lon, depth]], columns=["latitude", "longitude", "depth"])))[0])
        zone = zones["zone_names"][zone_id]
        hist = history_features(df, lat, lon, df["t"].max())

        row = pd.DataFrame([{
            "latitude": lat, "longitude": lon, "depth": depth, "depth_fixed": 0,
            **hist, "zone": zone,
        }])
        proba = model.predict_proba(row)[0, 1]

        # Probabilities are inflated by class_weight="balanced", so we show a level, not a percent
        if proba < 0.4:
            level, color = "Низкий", "🟢"
        elif proba < 0.6:
            level, color = "Средний", "🟡"
        else:
            level, color = "Высокий", "🔴"

        zone_hist = df[(df["zone"] == zone)]["strong"].mean() * 100
        m1, m2, m3 = st.columns(3)
        m1.metric("Зона", zone)
        m2.metric("Уровень риска", f"{color} {level}")
        m3.metric("Доля сильных в зоне (история)", f"{zone_hist:.1f}%")

        st.write(
            f"За последние 5 лет в радиусе 100 км: **{hist['past_count_100km']}** событий, "
            f"из них сильных **{hist['past_strong_share'] * 100:.0f}%**, "
            f"максимальная магнитуда **{hist['past_max_mag']:.1f}**."
        )
        st.caption("Ограничения: в глубоких зонах (Гиндукуш, Памир) модель почти не находит сильные события, а в мелких почти всегда считает толчок сильным. Главный фактор — глубина.")

# ---------- Tab 3: zone stats ----------
with tab_stats:
    conn = sqlite3.connect("seismo.db")
    stats = pd.read_sql("""
        SELECT zone, COUNT(*) AS events, ROUND(AVG(depth), 0) AS avg_depth_km,
               ROUND(AVG(mag), 2) AS avg_mag,
               ROUND(100.0 * SUM(mag >= 4.5) / COUNT(*), 1) AS strong_pct
        FROM events WHERE zone IS NOT NULL
        GROUP BY zone ORDER BY strong_pct DESC
    """, conn)
    reg = pd.read_sql("SELECT name, test_roc_auc, test_f1, test_recall, created_at FROM model_registry", conn)
    conn.close()

    st.subheader("Сейсмические зоны")
    st.dataframe(stats, width="stretch", hide_index=True)
    st.plotly_chart(px.bar(stats, x="zone", y="strong_pct", color="avg_depth_km",
                           labels={"strong_pct": "Сильных, %", "avg_depth_km": "Глубина, км"}),
                    width="stretch")

    st.subheader("Модель")
    st.dataframe(reg, width="stretch", hide_index=True)
