# ═══════════════════════════════════════════════════════════════════════════════
#  config.py  —  Configuration centrale
#  Seul fichier à modifier si votre environnement change
# ═══════════════════════════════════════════════════════════════════════════════

# ── SQL Server ────────────────────────────────────────────────────────────────
SERVER   = "AMAL_MASGHOUNI"
DATABASE = "JobsDW"          # Lecture ET écriture des résultats ML

# ── Driver ODBC (détecté automatiquement par 0_check.py) ─────────────────────
DRIVER = None   # sera rempli automatiquement

# ── Paramètres ML ─────────────────────────────────────────────────────────────
BEST_K            = 5       # Nombre de clusters K-Means
FREQ_THRESHOLD    = 0.20    # Skill requis si présent dans ≥ 20% des offres
MIN_CLASS_SAMPLES = 50      # Classes avec moins de X exemples supprimées
MERGE_SENIOR      = True    # Fusionner Senior → Junior

CLUSTER_LABELS = {
    0: "ML / AI Engineer",
    1: "Data Analyst / BI",
    2: "Data Engineer",
    3: "Cloud / Platform",
    4: "Generalist Scientist",
}

# ── Dossier modèles pickle ────────────────────────────────────────────────────
import os
MODELS_PATH = os.path.join(os.path.dirname(__file__), "models")
