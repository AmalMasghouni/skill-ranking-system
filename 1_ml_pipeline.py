# ═══════════════════════════════════════════════════════════════════════════════
#  1_ml_pipeline.py  —  Pipeline ML complet
#  Lit les données depuis JobsDW (vues SQL)
#  Écrit les résultats (clusters + importance) dans JobsDW
#  Sauvegarde les modèles en pickle pour Streamlit
#  LANCEZ : python 1_ml_pipeline.py
# ═══════════════════════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sqlalchemy import text
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, silhouette_score)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from db import get_engine
from config import (BEST_K, FREQ_THRESHOLD, MIN_CLASS_SAMPLES,
                    MERGE_SENIOR, CLUSTER_LABELS, MODELS_PATH)

os.makedirs(MODELS_PATH, exist_ok=True)
engine = get_engine()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 — Lire les données depuis JobsDW
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  ÉTAPE 1 — Lecture depuis JobsDW")
print("=" * 60)

# Lire la vue principale
jobs_SA = pd.read_sql("""
    SELECT
        j.job_key,
        j.job_title_short,
        j.salary_year_avg,
        j.job_schedule_type,
        j.country,
        j.company_name,
        j.platform_name,
        j.year,
        j.month,
        STRING_AGG(s.skill_name, ', ')
            WITHIN GROUP (ORDER BY s.skill_name) AS skill_name
    FROM dbo.vw_jobs_full          j
    LEFT JOIN dbo.bridge_job_skill b  ON j.job_key   = b.job_key
    LEFT JOIN dbo.dim_skill        s  ON b.skill_key = s.skill_key
    WHERE j.salary_year_avg IS NOT NULL
    GROUP BY
        j.job_key, j.job_title_short, j.salary_year_avg,
        j.job_schedule_type, j.country, j.company_name,
        j.platform_name, j.year, j.month
""", engine)

jobs_SA["skill_name"] = jobs_SA["skill_name"].fillna("NO_SKILL")
jobs_SA["country"]    = jobs_SA["country"].fillna("Unknown")
jobs_SA = jobs_SA.reset_index(drop=True)

print(f"  ✅ {len(jobs_SA):,} offres lues depuis JobsDW")
print(f"     Postes  : {jobs_SA['job_title_short'].nunique()}")
print(f"     Pays    : {jobs_SA['country'].nunique()}")
print(f"     Salaire : ${jobs_SA['salary_year_avg'].min():,.0f}"
      f" – ${jobs_SA['salary_year_avg'].max():,.0f}")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Explode skills (une ligne par job × skill)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  ÉTAPE 2 — Explode skills")
print("=" * 60)

exp = jobs_SA[["job_key", "job_title_short", "country",
               "salary_year_avg", "year", "month", "skill_name"]].copy()
exp["skill_name"] = exp["skill_name"].str.split(", ")
exp = exp.explode("skill_name")
exp["skill_name"] = exp["skill_name"].str.strip().str.upper()
exp = exp[
    exp["skill_name"].notna() &
    ~exp["skill_name"].isin(["", "NO_SKILL"])
].copy()

print(f"  ✅ {len(exp):,} lignes (job × skill)")
print(f"     {exp['skill_name'].nunique()} compétences uniques")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 — Nettoyage des classes + matrice binaire
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  ÉTAPE 3 — Préparation ML")
print("=" * 60)

# Fusionner Senior → Junior
if MERGE_SENIOR:
    MERGE_MAP = {
        "Senior Data Analyst":   "Data Analyst",
        "Senior Data Engineer":  "Data Engineer",
        "Senior Data Scientist": "Data Scientist",
    }
    jobs_SA["job_title_short"] = jobs_SA["job_title_short"].replace(MERGE_MAP)
    exp["job_title_short"]     = exp["job_title_short"].replace(MERGE_MAP)

# Supprimer classes trop rares
counts = jobs_SA["job_title_short"].value_counts()
valid  = counts[counts >= MIN_CLASS_SAMPLES].index
jobs_SA = jobs_SA[jobs_SA["job_title_short"].isin(valid)].reset_index(drop=True)
exp     = exp[exp["job_title_short"].isin(valid)].copy()

print(f"  Classes retenues ({len(valid)}) :")
for cls in sorted(valid):
    n = (jobs_SA["job_title_short"]==cls).sum()
    print(f"    → {cls:<35} {n:>6,} offres")

# Matrice binaire job × skill
skill_lists = jobs_SA["skill_name"].str.split(", ")
mlb = MultiLabelBinarizer()
X   = mlb.fit_transform(skill_lists)

le = LabelEncoder()
y  = le.fit_transform(jobs_SA["job_title_short"])

print(f"\n  Matrice : {X.shape}  (jobs × skills)")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 — K-Means Clustering
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"  ÉTAPE 4 — K-Means (k={BEST_K})")
print("=" * 60)

svd = TruncatedSVD(n_components=min(50, X.shape[1]-1), random_state=42)
X_r = svd.fit_transform(X)

kmeans = KMeans(n_clusters=BEST_K, random_state=42, n_init=10)
jobs_SA["cluster"]       = kmeans.fit_predict(X_r)
jobs_SA["cluster_label"] = jobs_SA["cluster"].map(CLUSTER_LABELS)

sil = silhouette_score(X_r, jobs_SA["cluster"],
                        sample_size=2000, random_state=42)
print(f"  Silhouette score : {sil:.4f}")

for c in sorted(jobs_SA["cluster"].unique()):
    lbl = CLUSTER_LABELS.get(c, f"Cluster {c}")
    n   = (jobs_SA["cluster"]==c).sum()
    sal = jobs_SA[jobs_SA["cluster"]==c]["salary_year_avg"].mean()
    print(f"  Cluster {c} — {lbl:<25} {n:>5,} offres  ${sal:,.0f}")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 — XGBoost Classifier
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  ÉTAPE 5 — XGBoost Classifier")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
weights = compute_sample_weight(class_weight="balanced", y=y_train)

xgb_model = XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric="mlogloss",
    random_state=42, n_jobs=-1
)
xgb_model.fit(
    X_train, y_train,
    sample_weight=weights,
    eval_set=[(X_test, y_test)],
    verbose=50
)

y_pred = xgb_model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred,
                                 target_names=le.classes_,
                                 output_dict=True)
cm     = confusion_matrix(y_test, y_pred)

print(f"\n  ✅ Accuracy : {acc:.2%}")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Pré-calcul skills requis par rôle
required_by_title = {}
for title in jobs_SA["job_title_short"].unique():
    n_jobs = len(jobs_SA[jobs_SA.job_title_short == title])
    freq   = (exp[exp.job_title_short == title]
               .groupby("skill_name")["job_key"].nunique() / n_jobs)
    required_by_title[title] = (freq[freq >= FREQ_THRESHOLD]
                                 .sort_values(ascending=False)
                                 .index.tolist())


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 6 — Écrire les résultats dans JobsDW
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  ÉTAPE 6 — Écriture résultats dans JobsDW")
print("=" * 60)

# ── 6a. ml_job_clusters ──────────────────────────────────────────────────────
cluster_df = jobs_SA[["job_key", "cluster", "cluster_label",
                        "salary_year_avg"]].copy()
cluster_df.columns = ["job_key", "cluster_id", "cluster_label",
                       "salary_year_avg"]

with engine.begin() as conn:
    conn.execute(text("TRUNCATE TABLE dbo.ml_job_clusters"))

cluster_df.to_sql("ml_job_clusters", engine,
                   if_exists="append", index=False,
                   schema="dbo", chunksize=500)
print(f"  ✅ ml_job_clusters  : {len(cluster_df):,} lignes")

# ── 6b. ml_skill_importance ──────────────────────────────────────────────────
skill_freq_df = (exp.groupby("skill_name")["job_key"]
                    .nunique().reset_index(name="job_count"))
salary_df     = (exp.groupby("skill_name")["salary_year_avg"]
                    .mean().reset_index(name="avg_salary"))

feat_imp = pd.DataFrame({
    "skill_name":     mlb.classes_,
    "xgb_importance": xgb_model.feature_importances_
}).sort_values("xgb_importance", ascending=False).reset_index(drop=True)

feat_imp["xgb_rank"] = (feat_imp["xgb_importance"]
                         .rank(ascending=False, method="dense")
                         .astype(int))
feat_imp = (feat_imp
    .merge(skill_freq_df, on="skill_name", how="left")
    .merge(salary_df,     on="skill_name", how="left"))

feat_imp["job_count"]  = feat_imp["job_count"].fillna(0)
feat_imp["avg_salary"] = feat_imp["avg_salary"].fillna(0).round(0)

feat_imp["global_rank"] = (feat_imp["job_count"]
                            .rank(ascending=False, method="dense")
                            .fillna(0)
                            .astype(int))

with engine.begin() as conn:
    conn.execute(text("TRUNCATE TABLE dbo.ml_skill_importance"))

feat_imp.to_sql("ml_skill_importance", engine,
                 if_exists="append", index=False,
                 schema="dbo", chunksize=500)
print(f"  ✅ ml_skill_importance : {len(feat_imp):,} lignes")

# ── 6c. Sauvegarder les modèles pickle ───────────────────────────────────────
models = {
    "mlb":               mlb,
    "svd":               svd,
    "kmeans":            kmeans,
    "xgb":               xgb_model,
    "le":                le,
    "cluster_labels":    CLUSTER_LABELS,
    "required_by_title": required_by_title,
    "accuracy":          round(acc, 4),
    "report":            report,
    "confusion_matrix":  cm.tolist(),
}
pkl_path = os.path.join(MODELS_PATH, "skill_models.pkl")
with open(pkl_path, "wb") as f:
    pickle.dump(models, f)
print(f"  ✅ skill_models.pkl  → {pkl_path}")

# ── Résumé final ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  RÉSUMÉ FINAL")
print("=" * 60)
print(f"  Accuracy XGBoost   : {acc:.2%}")
print(f"  Silhouette K-Means : {sil:.4f}")
print(f"  Skills indexés     : {len(mlb.classes_)}")
print(f"  Jobs analysés      : {len(jobs_SA):,}")

with engine.connect() as conn:
    for tbl in ["ml_job_clusters", "ml_skill_importance"]:
        n = conn.execute(text(f"SELECT COUNT(*) FROM dbo.{tbl}")).fetchone()[0]
        print(f"  {tbl:<30} : {n:,} lignes dans JobsDW")

print("\n  🚀 Lancez maintenant : streamlit run 2_app.py")
