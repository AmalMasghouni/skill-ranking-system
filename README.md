# Skill Ranking System — VS Code Project

## Architecture
```
JobsStaging (SA) ──MERGE SQL──► JobsDW (DW) ──Python──► ML ──► Streamlit
                                     ↑                            ↑
                                  SSMS                        VS Code
```

## Ordre d'exécution

### 1. Dans SSMS (déjà fait)
- Script 1 : Créer schéma DW
- Script 2 : ETL MERGE SA → DW
- Script 3 : Créer les vues analytiques

### 2. Dans VS Code (terminal Ctrl+`)

```bash
# Installer les dépendances
pip install -r requirements.txt

# Vérifier la connexion à JobsDW
python 0_check.py

# Pipeline ML : lit JobsDW → entraîne → écrit résultats dans JobsDW
python 1_ml_pipeline.py

# Lancer l'application Streamlit
streamlit run 2_app.py
```

## Fichiers
```
VSCode_Project/
├── config.py        ← Serveur + paramètres ML
├── db.py            ← Module connexion SQL Server
├── requirements.txt
├── 0_check.py       ← Test connexion + environnement
├── 1_ml_pipeline.py ← K-Means + XGBoost → résultats dans JobsDW
├── 2_app.py         ← Application Streamlit (8 pages)
└── models/          ← skill_models.pkl (généré automatiquement)
```

## Power BI
Connexion directe à JobsDW :
- Accueil → Obtenir des données → SQL Server
- Serveur : AMAL_MASGHOUNI  |  Base : JobsDW
- Importer les vues : vw_skill_jobtitle, vw_salary_by_country,
                      vw_cluster_skills, vw_jobs_full, vw_skill_salary
- Importer les tables ML : ml_skill_importance, ml_job_clusters
