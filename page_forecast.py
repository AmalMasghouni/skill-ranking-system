import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from sqlalchemy import text


def render_forecast_page(engine):

    st.title("📈 Skill Demand Forecasting")
    st.caption(
        "Prédiction de la demande future des compétences — "
        "modèle Prophet entraîné sur les séries temporelles mensuelles"
    )
    st.markdown("---")

    # ── Load data ─────────────────────────────────────────────
    @st.cache_data(ttl=600)
    def load_forecast(_engine):
        return pd.read_sql(
            "SELECT * FROM dbo.ml_skill_forecast ORDER BY skill_name, ds",
            _engine
        )

    try:
        df = load_forecast(engine)
    except Exception:
        st.error("Table ml_skill_forecast introuvable.")
        st.stop()

    df["ds"] = pd.to_datetime(df["ds"])

    # ── KPI ────────────────────────────────────────────────────
    future_df = df[df["is_forecast"] == 1]

    trend_counts = future_df.groupby("skill_name")["trend"].first().value_counts()

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Compétences analysées", df["skill_name"].nunique())
    k2.metric("📈 En hausse", trend_counts.get("hausse", 0))
    k3.metric("➡️ Stables", trend_counts.get("stable", 0))
    k4.metric("📉 En baisse", trend_counts.get("baisse", 0))

    st.markdown("---")

    # ── Tabs (ONLY 1 TAB LEFT) ────────────────────────────────
    tab1 = st.tabs(["🔍 Prédiction par compétence"])[0]

    with tab1:
        st.subheader("Prédiction pour une compétence")

        all_skills = sorted(df["skill_name"].unique())

        selected = st.selectbox(
            "Choisir une compétence",
            all_skills,
            index=all_skills.index("PYTHON") if "PYTHON" in all_skills else 0
        )

        df_skill = df[df["skill_name"] == selected].copy()
        hist_df = df_skill[df_skill["is_forecast"] == 0]
        fore_df = df_skill[df_skill["is_forecast"] == 1]

        # ── SAFE FIX (IMPORTANT) ───────────────────────────────
        if df_skill.empty:
            st.warning("Aucune donnée disponible pour cette compétence.")
            st.stop()

        trend = df_skill["trend"].iloc[0]
        trend_pct = df_skill["trend_pct"].iloc[0]

        trend_color = (
            "normal" if trend == "hausse"
            else "inverse" if trend == "baisse"
            else "off"
        )

        # KPIs
        m1, m2, m3 = st.columns(3)

        m1.metric("Compétence", selected)

        m2.metric(
            "Tendance",
            trend.upper(),
            delta=f"{trend_pct:+.1f}% sur 6 mois",
            delta_color=trend_color
        )

        m3.metric(
            "Dernière demande réelle",
            f"{int(hist_df['job_count'].iloc[-1]):,} offres/mois"
            if len(hist_df) > 0 else "N/A"
        )

        # ── GRAPH ───────────────────────────────────────────────
        fig = go.Figure()

        # confidence interval
        if len(fore_df) > 0:
            fig.add_trace(go.Scatter(
                x=pd.concat([fore_df["ds"], fore_df["ds"][::-1]]),
                y=pd.concat([fore_df["yhat_upper"], fore_df["yhat_lower"][::-1]]),
                fill="toself",
                fillcolor="rgba(24, 95, 165, 0.15)",
                line=dict(color="rgba(0,0,0,0)"),
                name="Intervalle de confiance"
            ))

        # real data
        fig.add_trace(go.Scatter(
            x=hist_df["ds"],
            y=hist_df["job_count"],
            mode="lines+markers",
            name="Demande réelle"
        ))

        # prophet history
        fig.add_trace(go.Scatter(
            x=hist_df["ds"],
            y=hist_df["yhat"],
            mode="lines",
            name="Tendance Prophet (historique)",
            line=dict(dash="dot")
        ))

        # forecast
        fig.add_trace(go.Scatter(
            x=fore_df["ds"],
            y=fore_df["yhat"],
            mode="lines+markers",
            name="Prédiction future"
        ))

        fig.update_layout(
            title=f"Demande mensuelle — {selected}",
            xaxis_title="Mois",
            yaxis_title="Nombre d'offres",
            height=420,
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

        # ── TABLE ───────────────────────────────────────────────
        with st.expander("Voir les prédictions"):
            st.dataframe(
                fore_df[["ds", "yhat", "yhat_lower", "yhat_upper"]]
                .rename(columns={
                    "ds": "Mois",
                    "yhat": "Prédiction",
                    "yhat_lower": "Borne basse",
                    "yhat_upper": "Borne haute"
                })
            )