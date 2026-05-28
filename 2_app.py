# ═══════════════════════════════════════════════════════════════════════════════
#  2_app.py  —  Application Streamlit connectée à JobsDW
#  Lance : streamlit run 2_app.py
# ═══════════════════════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import pickle, os
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import text

from db import get_engine
from config import CLUSTER_LABELS, MODELS_PATH

st.set_page_config(
    page_title="Skill Ranking System",
    page_icon="🧠",
    layout="wide"
)

# ── Connexion DW ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_db():
    return get_engine()

engine = get_db()

# ── Chargement données depuis JobsDW ──────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner="Chargement des données depuis JobsDW…")
def load_jobs():
    return pd.read_sql("""
        SELECT
            j.job_key,
            j.job_title_short,
            j.salary_year_avg,
            j.country,
            j.company_name,
            j.year,
            j.month,
            j.cluster_label,
            STRING_AGG(s.skill_name, ', ')
                WITHIN GROUP (ORDER BY s.skill_name) AS skill_name
        FROM dbo.vw_jobs_full          j
        LEFT JOIN dbo.bridge_job_skill b  ON j.job_key   = b.job_key
        LEFT JOIN dbo.dim_skill        s  ON b.skill_key = s.skill_key
        WHERE j.salary_year_avg IS NOT NULL
        GROUP BY
            j.job_key, j.job_title_short, j.salary_year_avg,
            j.country, j.company_name, j.year, j.month, j.cluster_label
    """, engine)

@st.cache_data(ttl=600, show_spinner="Chargement des compétences…")
def load_skills():
    return pd.read_sql(
        "SELECT * FROM dbo.ml_skill_importance ORDER BY xgb_rank",
        engine
    )

@st.cache_data(ttl=600)
def load_heatmap():
    return pd.read_sql("SELECT * FROM dbo.vw_skill_jobtitle", engine)

@st.cache_data(ttl=600)
def load_country():
    return pd.read_sql("SELECT * FROM dbo.vw_salary_by_country", engine)

@st.cache_data(ttl=600)
def load_clusters():
    return pd.read_sql(
        "SELECT * FROM dbo.vw_cluster_skills ORDER BY cluster_label, skill_count DESC",
        engine
    )

@st.cache_resource(show_spinner="Chargement des modèles ML…")
def load_models():
    path = os.path.join(MODELS_PATH, "skill_models.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)

# ── Tout charger ──────────────────────────────────────────────────────────────
try:
    jobs     = load_jobs()
    skills   = load_skills()
    heatmap  = load_heatmap()
    country  = load_country()
    clusters = load_clusters()
    models   = load_models()
except Exception as e:
    st.error(f"❌ Erreur de chargement : {e}")
    st.info("Lancez d'abord : **python 1_ml_pipeline.py**")
    st.stop()

mlb               = models["mlb"]
svd               = models["svd"]
kmeans_m          = models["kmeans"]
xgb_m             = models["xgb"]
le                = models["le"]
required_by_title = models["required_by_title"]
acc               = models.get("accuracy")
report            = models.get("report")
cm_data           = models.get("confusion_matrix")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🧠 Skill Advisor")
    st.markdown("*AI Career & Market Intelligence Platform*")
    st.markdown("---")

    mode = st.selectbox(
        "Navigation principale",
        [
            "📊 Explorer le marché",
            "📈 Tendances & Insights",
            "🎯 Développer mon profil"
        ]
    )
    st.markdown("---")

    if mode == "📊 Explorer le marché":
        page = st.radio(
            "Market Analytics",
            [
                "🏠 Tableau de bord",
                "🔥 Top Compétences",
                "🌍 Marchés par pays",
                "🌳 Répartition",
                "🔍 Explorer les offres",
            ]
        )
    elif mode == "📈 Tendances & Insights":
        page = st.radio(
            "AI Insights",
            [
                "🔵 Profils du marché",
                "📊 Compétences clés",
                "📈 Compétences de demain",
            ]
        )
    else:
        page = st.radio(
            "Career Tools",
            [
                "🎯 Conseiller carrière",
            ]
        )

    page = page.strip()

    st.markdown("---")
    st.caption(f"**{len(jobs):,}** offres analysées")
    st.caption(f"**{skills['skill_name'].nunique():,}** compétences")


# ── Fonction recommandation ───────────────────────────────────────────────────
def recommend(user_skills: list, target_role: str, top_n: int = 8):
    required   = required_by_title.get(target_role, [])
    if not required:
        return None
    user_upper = [s.strip().upper() for s in user_skills if s.strip()]
    matched    = [s for s in required if s in user_upper]
    missing    = [s for s in required if s not in user_upper]
    readiness  = round(len(matched) / len(required) * 100, 1)

    imp_map  = skills.set_index("skill_name")["xgb_importance"].to_dict()
    sal_map  = skills.set_index("skill_name")["avg_salary"].to_dict()
    freq_map = skills.set_index("skill_name")["job_count"].to_dict()

    recs = sorted(
        missing,
        key=lambda s: imp_map.get(s,0)*0.5 + (freq_map.get(s,0)/10000)*0.5,
        reverse=True
    )[:top_n]

    recs_detail = [{
        "skill":      s,
        "importance": round(imp_map.get(s, 0), 4),
        "avg_salary": int(sal_map.get(s, 0)),
        "demand":     int(freq_map.get(s, 0)),
    } for s in recs]

    user_vec    = mlb.transform([user_upper])
    pred_role   = le.inverse_transform(xgb_m.predict(user_vec))[0]
    cluster_id  = kmeans_m.predict(svd.transform(user_vec))[0]
    cluster_lbl = CLUSTER_LABELS.get(int(cluster_id), f"Cluster {cluster_id}")

    role_df = jobs[jobs["job_title_short"] == target_role]
    market  = {
        "avg_salary":    int(role_df["salary_year_avg"].mean()) if len(role_df) else 0,
        "postings":      len(role_df),
        "top_countries": role_df["country"].value_counts().head(5).index.tolist(),
    }
    return dict(readiness=readiness, matched=matched, missing=recs_detail,
                predicted_role=pred_role, cluster_label=cluster_lbl,
                market=market)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : TABLEAU DE BORD
# ════════════════════════════════════════════════════════════════════════════════
if page == "🏠 Tableau de bord":
    st.title("🧠 Skill Ranking System")
    st.caption("Tableau de bord connecté à **JobsDW** sur `AMAL_MASGHOUNI`")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Offres analysées",    f"{len(jobs):,}")
    c2.metric("Compétences uniques", f"{skills['skill_name'].nunique():,}")
    c3.metric("Salaire moyen",       f"${jobs['salary_year_avg'].mean():,.0f}")
    c4.metric("Pays couverts",       f"{jobs['country'].nunique():,}")

    col_a, col_b = st.columns(2)
    with col_a:
        sal = (jobs.groupby("job_title_short")["salary_year_avg"]
               .mean().sort_values().reset_index())
        st.plotly_chart(px.bar(
            sal, x="salary_year_avg", y="job_title_short",
            orientation="h", title="Salaire moyen par poste",
            color="salary_year_avg", color_continuous_scale="Viridis",
            labels={"salary_year_avg": "Salaire ($)", "job_title_short": "Poste"}
        ), use_container_width=True)
    with col_b:
        top10 = skills.nlargest(10, "job_count")
        st.plotly_chart(px.bar(
            top10, x="skill_name", y="job_count",
            title="Top 10 compétences les plus demandées",
            color="job_count", color_continuous_scale="Magma",
            labels={"job_count": "Offres", "skill_name": "Compétence"}
        ), use_container_width=True)

    


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : TOP COMPÉTENCES (heatmap)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔥 Top Compétences":
    st.title("🔥 Top Compétences")
    st.caption("Source : vue `vw_skill_jobtitle` dans JobsDW")

    top_n = st.slider("Top N compétences", 10, 50, 25)
    roles = st.multiselect(
        "Filtrer les postes",
        sorted(heatmap["job_title_short"].dropna().unique()),
        default=sorted(heatmap["job_title_short"].dropna().unique())
    )

    top_s = (heatmap.groupby("skill_name")["job_count"]
             .sum().nlargest(top_n).index)
    hm = heatmap[
        heatmap["skill_name"].isin(top_s) &
        heatmap["job_title_short"].isin(roles)
    ]
    pivot = hm.pivot_table(index="skill_name", columns="job_title_short",
                            values="job_count", aggfunc="sum", fill_value=0)
    st.plotly_chart(px.imshow(
        pivot, color_continuous_scale="YlOrRd",
        title=f"Compétences × Poste (Top {top_n})",
        aspect="auto", height=max(500, top_n * 22)
    ), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : MARCHÉS PAR PAYS (country lens)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🌍 Marchés par pays":
    st.title("🌍 Marchés par pays")
    st.caption("Source : vue `vw_salary_by_country` dans JobsDW")
    st.markdown("---")

    top_ctry = (country.groupby("country")["job_count"].sum()
                .sort_values(ascending=False).head(30).index.tolist())

    cc1, cc2, cc3 = st.columns([2, 2, 1])
    with cc1:
        selected = st.selectbox("Pays / marché",
                                 ["🌍 Global (tous)"] + top_ctry)
    with cc2:
        roles_c = st.multiselect(
            "Postes",
            sorted(country["job_title_short"].dropna().unique()),
            default=sorted(country["job_title_short"].dropna().unique())
        )
    with cc3:
        top_n_c = st.slider("Top N", 10, 50, 25, step=5)

    IS_GLOBAL  = selected == "🌍 Global (tous)"
    df_c       = country if IS_GLOBAL else country[country["country"]==selected]
    df_c       = df_c[df_c["job_title_short"].isin(roles_c)]

    global_total  = country["job_count"].sum()
    ctry_total    = df_c["job_count"].sum()
    global_salary = country["avg_salary"].mean()
    ctry_salary   = df_c["avg_salary"].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Marché",        selected.replace("🌍 ", ""))
    k2.metric("Offres",        f"{int(ctry_total):,}",
              delta=f"{ctry_total/global_total*100:.1f}% du global")
    k3.metric("Salaire moyen", f"${ctry_salary:,.0f}",
              delta=f"${ctry_salary-global_salary:+,.0f} vs global")
    k4.metric("Skills suivis", f"{df_c['skill_name'].nunique()}")
    st.markdown("---")

    top_s  = (df_c.groupby("skill_name")["job_count"]
              .sum().nlargest(top_n_c).index.tolist())
    df_piv = df_c[df_c["skill_name"].isin(top_s)]
    pivot  = df_piv.pivot_table(index="skill_name",
                                  columns="job_title_short",
                                  values="job_count",
                                  aggfunc="sum", fill_value=0)
    if not pivot.empty:
        fig = go.Figure(go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale="YlOrRd",
            colorbar=dict(title="Offres")
        ))
        fig.update_layout(
            title=f"{'Global' if IS_GLOBAL else selected} — Top {top_n_c}",
            yaxis=dict(autorange="reversed"),
            height=max(500, top_n_c * 22),
            margin=dict(l=160, r=40, t=60, b=80)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Aucune donnée pour cette sélection.")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : RÉPARTITION (treemap)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🌳 Répartition":
    st.title("🌳 Répartition des compétences")
    st.caption("Source : `ml_skill_importance` + `vw_skill_jobtitle` dans JobsDW")

    color_by = st.radio(
        "Couleur selon",
        ["Fréquence", "Salaire moyen", "Importance XGBoost"],
        horizontal=True
    )
    top_n = st.slider("Top N", 20, 120, 60)
    col_map = {"Fréquence": "job_count",
               "Salaire moyen": "avg_salary",
               "Importance XGBoost": "xgb_importance"}
    col = col_map[color_by]

    skill_type = (heatmap[["skill_name", "skill_type"]]
                  .drop_duplicates()
                  .set_index("skill_name")["skill_type"].to_dict())
    df_tm = skills.nlargest(top_n, "job_count").copy()
    df_tm["skill_type"] = df_tm["skill_name"].map(skill_type).fillna("HARD")

    st.plotly_chart(px.treemap(
        df_tm,
        path=[px.Constant("Toutes les compétences"), "skill_type", "skill_name"],
        values="job_count", color=col,
        color_continuous_scale="RdYlGn",
        title=f"TreeMap — couleur = {color_by}",
        height=650
    ), use_container_width=True)

    st.subheader("Tableau complet")
    st.dataframe(
        skills[["skill_name", "job_count", "avg_salary",
                "xgb_importance", "xgb_rank", "global_rank"]]
        .reset_index(drop=True),
        use_container_width=True
    )


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : EXPLORER LES OFFRES
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Explorer les offres":
    st.title("🔍 Explorer les offres d'emploi")

    col1, col2, col3 = st.columns(3)
    roles_f   = col1.multiselect(
        "Poste",
        sorted(jobs["job_title_short"].dropna().unique()),
        default=sorted(jobs["job_title_short"].dropna().unique())
    )
    country_f = col2.multiselect(
        "Pays",
        sorted(jobs["country"].value_counts().head(20).index),
        default=[]
    )
    skill_f = col3.text_input("Compétence contient")

    sal_min   = int(jobs["salary_year_avg"].min())
    sal_max   = int(jobs["salary_year_avg"].max())
    sal_range = st.slider("Plage de salaire ($)", sal_min, sal_max,
                           (sal_min, sal_max))

    df_f = jobs[
        jobs["job_title_short"].isin(roles_f) &
        jobs["salary_year_avg"].between(*sal_range)
    ]
    if country_f:
        df_f = df_f[df_f["country"].isin(country_f)]
    if skill_f:
        df_f = df_f[
            df_f["skill_name"].str.upper()
            .str.contains(skill_f.upper(), na=False)
        ]

    st.markdown(f"**{len(df_f):,} offres trouvées**")
    st.dataframe(
        df_f[["job_title_short", "company_name", "country",
              "salary_year_avg", "skill_name", "cluster_label", "year"]]
        .sort_values("salary_year_avg", ascending=False)
        .reset_index(drop=True),
        use_container_width=True,
        height=500
    )


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : PROFILS DU MARCHÉ (clusters)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔵 Profils du marché":
    st.title("🔵 Profils du marché")
    st.caption("Source : `ml_job_clusters` + `vw_cluster_skills` dans JobsDW")

    c1, c2 = st.columns(2)
    with c1:
        cnt = jobs.groupby("cluster_label").size().reset_index(name="count")
        st.plotly_chart(px.bar(
            cnt, x="cluster_label", y="count",
            color="cluster_label", title="Offres par cluster"
        ), use_container_width=True)
    with c2:
        sal_cl = (jobs.groupby("cluster_label")["salary_year_avg"]
                  .mean().reset_index())
        st.plotly_chart(px.bar(
            sal_cl, x="cluster_label", y="salary_year_avg",
            color="cluster_label", title="Salaire moyen par cluster",
            labels={"salary_year_avg": "Salaire ($)"}
        ), use_container_width=True)

    st.subheader("Top compétences par cluster")
    sel = st.selectbox("Sélectionner un cluster",
                        sorted(clusters["cluster_label"].unique()))
    top_c = (clusters[clusters["cluster_label"]==sel]
             .sort_values("skill_count", ascending=False).head(10))
    st.plotly_chart(px.bar(
        top_c, x="skill_count", y="skill_name", orientation="h",
        color="skill_count", color_continuous_scale="Purples",
        title=f"Top compétences — {sel}"
    ), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : COMPÉTENCES CLÉS (XGBoost rankings)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📊 Compétences clés":
    st.title("📊 Compétences clés")
    st.caption("Source : `ml_skill_importance` dans JobsDW")

    if acc:
        st.subheader("Performance du modèle XGBoost")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy",        f"{acc:.2%}")
        k2.metric("Macro F1",        f"{report['macro avg']['f1-score']:.2%}")
        k3.metric("Macro Précision", f"{report['macro avg']['precision']:.2%}")
        k4.metric("Macro Rappel",    f"{report['macro avg']['recall']:.2%}")
        st.markdown("---")

    if report:
        st.subheader("Rapport par classe")
        classes = [k for k in report
                   if k not in ("accuracy", "macro avg", "weighted avg")]
        st.dataframe(pd.DataFrame([{
            "Poste":     c,
            "Précision": f"{report[c]['precision']:.2%}",
            "Rappel":    f"{report[c]['recall']:.2%}",
            "F1":        f"{report[c]['f1-score']:.2%}",
            "Support":   int(report[c]["support"])
        } for c in classes]), use_container_width=True, hide_index=True)
        st.markdown("---")

    if cm_data:
        st.subheader("Matrice de confusion")
        st.plotly_chart(px.imshow(
            np.array(cm_data),
            x=le.classes_, y=le.classes_,
            color_continuous_scale="Blues",
            title="Matrice de confusion — XGBoost",
            labels={"x": "Prédit", "y": "Réel", "color": "Offres"},
            text_auto=True, height=500
        ), use_container_width=True)
        st.markdown("---")

    top_n = st.slider("Top N compétences", 10, 60, 30)
    fig = px.bar(
        skills.head(top_n), x="xgb_importance", y="skill_name",
        orientation="h", color="xgb_importance",
        color_continuous_scale="Plasma",
        title=f"Top {top_n} compétences les plus prédictives",
        height=max(500, top_n * 22),
        labels={"xgb_importance": "Importance", "skill_name": "Compétence"}
    )
    fig.update_layout(yaxis={"autorange": "reversed"})
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : COMPÉTENCES DE DEMAIN (Prophet forecasting)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📈 Compétences de demain":
    from page_forecast import render_forecast_page
    render_forecast_page(engine)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE : CONSEILLER CARRIÈRE
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Conseiller carrière":
    st.title("🎯 Conseiller carrière")
    st.caption("Entrez vos compétences — obtenez un plan d'action personnalisé")
    st.markdown("---")

    col_in, col_out = st.columns([1, 2])
    with col_in:
        target_role = st.selectbox("Rôle visé",
                                    sorted(required_by_title.keys()))
        user_input  = st.multiselect("Vos compétences actuelles",
                                      sorted(mlb.classes_))
        custom_raw  = st.text_input("Ajouter des compétences (virgule)")
        custom_list = [s.strip() for s in custom_raw.split(",") if s.strip()]
        all_user    = user_input + custom_list
        run         = st.button("Analyser mon profil", type="primary",
                                 use_container_width=True)

    with col_out:
        if run:
            if not all_user:
                st.warning("Sélectionnez au moins une compétence.")
            else:
                res = recommend(all_user, target_role)
                if not res:
                    st.warning("Aucune donnée pour ce rôle.")
                else:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Préparation",          f"{res['readiness']}%")
                    m2.metric("Profil le plus proche", res["cluster_label"])
                    m3.metric("XGBoost prédit",        res["predicted_role"])
                    st.markdown("---")

                    st.subheader("Compétences à apprendre en priorité")
                    if not res["missing"]:
                        st.success("Vous avez toutes les compétences clés !")
                    else:
                        df_r = pd.DataFrame(res["missing"])
                        fig = px.bar(
                            df_r, x="importance", y="skill",
                            orientation="h", color="avg_salary",
                            color_continuous_scale="RdYlGn",
                            hover_data=["avg_salary", "demand"],
                            title="Compétences recommandées",
                            labels={"importance": "Importance XGBoost",
                                    "skill": "Compétence",
                                    "avg_salary": "Salaire moy. ($)"}
                        )
                        fig.update_layout(yaxis={"autorange": "reversed"})
                        st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Marché pour ce rôle")
                    mi1, mi2 = st.columns(2)
                    mi1.metric("Salaire moyen", f"${res['market']['avg_salary']:,}")
                    mi2.metric("Offres actives", f"{res['market']['postings']:,}")
                    st.markdown("**Pays recruteurs :** " +
                                ", ".join(res["market"]["top_countries"]))
                    st.markdown("---")
                    st.subheader("Compétences déjà acquises")
                    st.write(" | ".join(res["matched"]) if res["matched"]
                             else "Aucune encore")