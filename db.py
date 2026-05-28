# ═══════════════════════════════════════════════════════════════════════════════
#  db.py  —  Module de connexion SQL Server
#  Importé par tous les autres scripts : from db import get_engine
# ═══════════════════════════════════════════════════════════════════════════════

import pyodbc
from sqlalchemy import create_engine
import config

def detect_driver() -> str:
    """Détecte automatiquement le meilleur driver ODBC disponible."""
    available = pyodbc.drivers()
    for preferred in [
        "ODBC Driver 18 for SQL Server",
        "ODBC Driver 17 for SQL Server",
        "SQL Server Native Client 11.0",
        "SQL Server",
    ]:
        if preferred in available:
            return preferred
    raise RuntimeError(
        f"Aucun driver ODBC SQL Server trouvé.\n"
        f"Drivers disponibles : {available}\n"
        f"Téléchargez : https://aka.ms/downloadmsodbcsql"
    )

def get_engine(database: str = None):
    """
    Retourne un engine SQLAlchemy connecté à SQL Server.
    Par défaut se connecte à config.DATABASE (JobsDW).
    """
    db     = database or config.DATABASE
    driver = config.DRIVER or detect_driver()

    # Sauvegarder le driver détecté dans config
    if config.DRIVER is None:
        config.DRIVER = driver

    conn_str = (
        f"mssql+pyodbc://{config.SERVER}/{db}"
        f"?driver={driver.replace(' ', '+')}"
        f"&trusted_connection=yes"
        f"&TrustServerCertificate=yes"
    )
    return create_engine(conn_str, fast_executemany=True)
