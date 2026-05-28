# ═══════════════════════════════════════════════════════════════════════════════
#  2_skill_forecast.py  —  Prédiction de demande future avec Prophet
#  Lit depuis JobsDW → entraîne Prophet par skill → écrit dans JobsDW
#  LANCEZ : python 2_skill_forecast.py
#  INSTALLER D'ABORD : pip install prophet
# ═══════════════════════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sqlalchemy import create_engine, text
from prophet import Prophet
from db import get_engine

print("=" * 60)
print("  SKILL DEMAND FORECASTING — Prophet")
print("=" * 60)

engine = get_engine()
# Installer CmdStan si nécessaire
import cmdstanpy
try:
    cmdstanpy.cmdstan_path()
except Exception:
    cmdstanpy.install_cmdstan()
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 — Lire les séries temporelles depuis JobsDW
# ══════════════════════════════════════════════════════════════════════════════
print("\n  [1/4] Lecture des séries temporelles depuis JobsDW...")

# Séries mensuelles : nb d'offres par skill par mois
ts_query = """
    SELECT
        s.skill_name,
        d.year,
        d.month,
        COUNT(DISTINCT f.job_key) AS job_count
    FROM dbo.fact_job          f
    JOIN dbo.bridge_job_skill  b  ON f.job_key   = b.job_key
    JOIN dbo.dim_skill         s  ON b.skill_key = s.skill_key
    JOIN dbo.dim_date          d  ON f.date_key  = d.date_key
    WHERE d.year  IS NOT NULL
      AND d.month IS NOT NULL
      AND d.year  > 0
      AND d.month > 0
    GROUP BY s.skill_name, d.year, d.month
    ORDER BY s.skill_name, d.year, d.month
"""

ts_df = pd.read_sql(ts_query, engine)
ts_df["ds"] = pd.to_datetime(
    ts_df["year"].astype(str) + "-" +
    ts_df["month"].astype(str).str.zfill(2) + "-01"
)

print(f"  ✅ {len(ts_df):,} points temporels chargés")
print(f"     Compétences : {ts_df['skill_name'].nunique()}")
print(f"     Période     : {ts_df['ds'].min().date()} → {ts_df['ds'].max().date()}")

# Garder seulement les skills avec assez de données (≥ 6 mois)
skill_counts = ts_df.groupby("skill_name")["ds"].nunique()
valid_skills  = skill_counts[skill_counts >= 6].index.tolist()
ts_df         = ts_df[ts_df["skill_name"].isin(valid_skills)]

print(f"     Skills avec ≥6 mois de données : {len(valid_skills)}")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Créer la table de résultats dans JobsDW
# ══════════════════════════════════════════════════════════════════════════════
print("\n  [2/4] Création de la table ml_skill_forecast dans JobsDW...")

with engine.begin() as conn:
    conn.execute(text("""
        IF NOT EXISTS (
            SELECT 1 FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_NAME = 'ml_skill_forecast'
        )
        CREATE TABLE dbo.ml_skill_forecast (
            skill_name   NVARCHAR(100) NOT NULL,
            ds           DATE          NOT NULL,
            job_count    FLOAT,        -- valeur réelle (NULL si futur)
            yhat         FLOAT,        -- prédiction Prophet
            yhat_lower   FLOAT,        -- borne inférieure (incertitude)
            yhat_upper   FLOAT,        -- borne supérieure (incertitude)
            is_forecast  BIT,          -- 0 = historique, 1 = prédiction future
            trend        NVARCHAR(20), -- 'hausse', 'stable', 'baisse'
            trend_pct    FLOAT,        -- % de changement prédit
            PRIMARY KEY (skill_name, ds)
        )
    """))
    conn.execute(text("TRUNCATE TABLE dbo.ml_skill_forecast"))

print("  ✅ Table ml_skill_forecast prête")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 — Entraîner Prophet pour chaque compétence
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n  [3/4] Entraînement Prophet pour {len(valid_skills)} compétences...")
print("        (6 mois de prédiction pour chaque)\n")

FORECAST_MONTHS = 6   # nombre de mois à prédire
all_results     = []
errors          = []

for i, skill in enumerate(valid_skills):
    try:
        # Préparer les données pour Prophet
        df_skill = (
            ts_df[ts_df["skill_name"] == skill]
            [["ds", "job_count"]]
            .rename(columns={"job_count": "y"})
            .sort_values("ds")
            .reset_index(drop=True)
        )

        # Prophet demande au moins 2 points
        if len(df_skill) < 2:
            continue

        # Entraîner Prophet
        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="additive",
            interval_width=0.80,       # 80% intervalle de confiance
            changepoint_prior_scale=0.3
        )
        model.fit(df_skill)

        # Prédire : historique + 6 mois futurs
        future   = model.make_future_dataframe(
            periods=FORECAST_MONTHS, freq="MS"
        )
        forecast = model.predict(future)

        # Calculer la tendance (dernier mois réel vs dernier mois prédit)
        last_real    = df_skill["y"].iloc[-1]
        last_pred    = forecast["yhat"].iloc[-1]
        trend_pct    = ((last_pred - last_real) / last_real * 100
                        if last_real > 0 else 0)
        trend_label  = ("hausse" if trend_pct > 5
                        else "baisse" if trend_pct < -5
                        else "stable")

        # Construire les lignes de résultats
        max_hist_date = df_skill["ds"].max()

        for _, row in forecast.iterrows():
            is_forecast = 1 if row["ds"] > max_hist_date else 0
            real_val    = (
                df_skill[df_skill["ds"] == row["ds"]]["y"].values[0]
                if not is_forecast and row["ds"] in df_skill["ds"].values
                else None
            )
            all_results.append({
                "skill_name":  skill,
                "ds":          row["ds"].date(),
                "job_count":   real_val,
                "yhat":        max(0, round(row["yhat"], 2)),
                "yhat_lower":  max(0, round(row["yhat_lower"], 2)),
                "yhat_upper":  max(0, round(row["yhat_upper"], 2)),
                "is_forecast": is_forecast,
                "trend":       trend_label,
                "trend_pct":   round(trend_pct, 2),
            })

        if (i + 1) % 10 == 0:
            print(f"    {i+1}/{len(valid_skills)} — {skill:<30}"
                  f" trend={trend_label} ({trend_pct:+.1f}%)")

    except Exception as e:
        errors.append((skill, str(e)))

print(f"\n  ✅ {len(valid_skills) - len(errors)} modèles entraînés")
if errors:
    print(f"  ⚠️  {len(errors)} erreurs ignorées")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 — Écrire dans JobsDW
# ══════════════════════════════════════════════════════════════════════════════

# ── Écriture dans JobsDW ─────────────────────────────────────────────────────
print(f"\n  [4/4] Écriture dans JobsDW...")

if not all_results:
    print("  ❌ Aucun résultat — vérifiez les erreurs ci-dessus")
    if errors:
        print(f"  Première erreur : {errors[0]}")
else:
    results_df = pd.DataFrame(all_results)
    results_df.to_sql(
        "ml_skill_forecast", engine,
        if_exists="append", index=False,
        schema="dbo", chunksize=500
    )
    print(f"  ✅ ml_skill_forecast : {len(results_df):,} lignes écrites")

    # Résumé des tendances
    future_df = results_df[results_df["is_forecast"] == 1]
    if len(future_df) > 0:
        trend_summary = (
            future_df.groupby(["skill_name", "trend"])
            .first().reset_index()
            .groupby("trend")["skill_name"].count()
        )
        print("\n  Résumé des tendances :")
        for trend, count in trend_summary.items():
            emoji = "📈" if trend == "hausse" else "📉" if trend == "baisse" else "➡️"
            print(f"    {emoji} {trend:<8} : {count} compétences")
print(f"  ✅ ml_skill_forecast : {len(results_df):,} lignes écrites")

# Résumé des tendances
trend_summary = (
    results_df[results_df["is_forecast"] == 1]
    .groupby(["skill_name", "trend"])
    .first()
    .reset_index()
    .groupby("trend")["skill_name"]
    .count()
)
print("\n  Résumé des tendances :")
for trend, count in trend_summary.items():
    emoji = "📈" if trend == "hausse" else "📉" if trend == "baisse" else "➡️"
    print(f"    {emoji} {trend:<8} : {count} compétences")

# Top 5 en hausse
top_rising = (
    results_df[results_df["trend"] == "hausse"]
    .groupby("skill_name")["trend_pct"].first()
    .sort_values(ascending=False).head(5)
)
print("\n  Top 5 compétences en HAUSSE :")
for skill, pct in top_rising.items():
    print(f"    📈 {skill:<25} +{pct:.1f}%")

# Top 5 en baisse
top_falling = (
    results_df[results_df["trend"] == "baisse"]
    .groupby("skill_name")["trend_pct"].first()
    .sort_values().head(5)
)
print("\n  Top 5 compétences en BAISSE :")
for skill, pct in top_falling.items():
    print(f"    📉 {skill:<25} {pct:.1f}%")

print("\n  🚀 Lancez Streamlit pour voir les prédictions !")
