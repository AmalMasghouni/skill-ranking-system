# ═══════════════════════════════════════════════════════════════════════════════
#  0_check.py  —  Vérifie l'environnement et teste la connexion à JobsDW
#  LANCEZ EN PREMIER : python 0_check.py
# ═══════════════════════════════════════════════════════════════════════════════

import sys

print("=" * 60)
print("  VÉRIFICATION ENVIRONNEMENT")
print("=" * 60)

# ── 1. Librairies Python ──────────────────────────────────────────────────────
REQUIRED = [
    "pyodbc", "sqlalchemy", "pandas", "numpy",
    "sklearn", "xgboost", "streamlit", "plotly"
]
missing = []
for lib in REQUIRED:
    try:
        __import__(lib)
        print(f"  ✅ {lib}")
    except ImportError:
        print(f"  ❌ {lib}  ← manquant")
        missing.append(lib)

if missing:
    fix = " ".join(m.replace("sklearn","scikit-learn") for m in missing)
    print(f"\n  Installez : pip install {fix}")
    sys.exit(1)

# ── 2. Driver ODBC ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  DRIVERS ODBC")
print("=" * 60)

import pyodbc
drivers = [d for d in pyodbc.drivers() if "SQL Server" in d]
if not drivers:
    print("  ❌ Aucun driver SQL Server trouvé")
    print("  → https://aka.ms/downloadmsodbcsql")
    sys.exit(1)
for d in drivers:
    print(f"  ✅ {d}")

# ── 3. Connexion JobsDW ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  CONNEXION JobsDW")
print("=" * 60)

from db import get_engine
from sqlalchemy import text

engine = get_engine()
try:
    with engine.connect() as conn:
        # Nom de la base
        db_name = conn.execute(text("SELECT DB_NAME()")).fetchone()[0]
        print(f"  ✅ Connecté à : {db_name}")

        # Tables disponibles
        tables = conn.execute(text("""
            SELECT TABLE_NAME, TABLE_TYPE
            FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_TYPE IN ('BASE TABLE','VIEW')
            ORDER BY TABLE_TYPE DESC, TABLE_NAME
        """)).fetchall()

        base_tables = [t[0] for t in tables if t[1]=="BASE TABLE"]
        views       = [t[0] for t in tables if t[1]=="VIEW"]

        print(f"\n  Tables ({len(base_tables)}) :")
        for t in base_tables:
            cnt = conn.execute(text(f"SELECT COUNT(*) FROM dbo.[{t}]")).fetchone()[0]
            print(f"    → {t:<30} {cnt:>10,} lignes")

        print(f"\n  Vues ({len(views)}) :")
        for v in views:
            print(f"    → {v}")

except Exception as e:
    print(f"  ❌ Erreur : {e}")
    print("\n  Vérifiez :")
    print("  1. SQL Server tourne   (services.msc → SQL Server SQLEXPRESS)")
    print("  2. config.py → SERVER = nom exact de SSMS")
    print("  3. JobsDW existe dans SSMS")
    sys.exit(1)

print("\n" + "=" * 60)
print("  🚀 Tout est prêt — lancez : python 1_ml_pipeline.py")
print("=" * 60)
