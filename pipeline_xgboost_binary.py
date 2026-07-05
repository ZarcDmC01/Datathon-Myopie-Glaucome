import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
    classification_report, roc_curve
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================

dff = pd.read_csv('Merged.csv', sep=';', index_col=None)
print(f"[1] Données chargées : {dff.shape[0]} lignes, {dff.shape[1]} colonnes")

dff.dropna(inplace=True)
print(f"    Après suppression des NaN : {dff.shape[0]} lignes")

# Recodage binaire : 0 = stable, 1 = évolution (target 1 ou 2)
dff['target_bin'] = dff['target'].apply(lambda x: 0 if x == 0 else 1)

print(f"\n    Distribution originale :\n{dff['target'].value_counts().sort_index()}")
print(f"\n    Distribution binaire :\n{dff['target_bin'].value_counts().sort_index()}")
print(f"      0 = stable | 1 = évolution\n")

X = dff.drop(columns=['target', 'target_bin'])
y = dff['target_bin']

print(f"    Features : {X.shape[1]} colonnes")

# =============================================================================
# 2. SPLIT TRAIN / TEST
# =============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"\n[2] Split : {len(X_train)} train | {len(X_test)} test")
print(f"    Train → 0:{sum(y_train==0)}  1:{sum(y_train==1)}")
print(f"    Test  → 0:{sum(y_test==0)}  1:{sum(y_test==1)}\n")

# =============================================================================
# 3. PRÉTRAITEMENT
# =============================================================================

numeric_features     = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

print(f"[3] Prétraitement")
print(f"    Colonnes numériques    : {len(numeric_features)}")
print(f"    Colonnes catégorielles : {len(categorical_features)}\n")

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer,     numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# =============================================================================
# 4. PIPELINE COMPLET : Prétraitement → Sélection → SMOTE → XGBoost
# =============================================================================
# CORRECTION CLÉ : on réduit les features AVANT SMOTE
# SelectKBest garde les K features les plus discriminantes (test ANOVA F)
# Ici K=100 : bien plus petit que 1080, adapté à 130 lignes

K_FEATURES = 100  # ← ajustez si besoin (ex: 50, 150, 200)

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,           # Réduit vs avant (6→4) pour limiter l'overfitting
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.5,  # Réduit (0.8→0.5) : moins de features par arbre
    min_child_weight=5,    # Nouveau : évite les splits sur trop peu d'exemples
    gamma=1,               # Nouveau : regularisation sur le gain minimal de split
    reg_alpha=0.1,         # Régularisation L1
    reg_lambda=1.0,        # Régularisation L2
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

# ImbPipeline (imblearn) gère SMOTE dans le pipeline sklearn correctement
pipeline = ImbPipeline(steps=[
    ("preprocessor", preprocessor),
    ("selector",     SelectKBest(f_classif, k=K_FEATURES)),  # Sélection des K meilleures features
    ("smote",        SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=42)),
    ("model",        xgb)
])

print(f"[4] Pipeline : Prétraitement → SelectKBest(k={K_FEATURES}) → SMOTE → XGBoost\n")

# =============================================================================
# 5. VALIDATION CROISÉE STRATIFIÉE (StratifiedKFold, 5 folds)
# =============================================================================
# CORRECTION CLÉ : avec 130 lignes, la CV est bien plus fiable qu'un seul split

print("[5] Validation croisée (StratifiedKFold, 5 folds)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = cross_validate(
    pipeline, X, y,
    cv=cv,
    scoring=['accuracy', 'f1', 'roc_auc'],
    return_train_score=True,
    n_jobs=-1
)

print(f"    Accuracy  test  : {cv_results['test_accuracy'].mean():.4f}  ± {cv_results['test_accuracy'].std():.4f}")
print(f"    F1        test  : {cv_results['test_f1'].mean():.4f}  ± {cv_results['test_f1'].std():.4f}")
print(f"    AUC       test  : {cv_results['test_roc_auc'].mean():.4f}  ± {cv_results['test_roc_auc'].std():.4f}")
print(f"    Accuracy  train : {cv_results['train_accuracy'].mean():.4f}  (si >> test → overfitting)")
print()

# =============================================================================
# 6. ENTRAÎNEMENT FINAL + ÉVALUATION SUR LE TEST HOLD-OUT
# =============================================================================

print("[6] Entraînement final sur tout le train + évaluation sur test hold-out")
pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
proba = pipeline.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds, average='weighted', zero_division=0)
recall    = recall_score(y_test, preds, average='weighted', zero_division=0)
f1        = f1_score(y_test, preds, average='weighted', zero_division=0)
auc       = roc_auc_score(y_test, proba)

print(f"\n    Accuracy  : {accuracy:.4f}")
print(f"    Precision : {precision:.4f}")
print(f"    Recall    : {recall:.4f}")
print(f"    F1-Score  : {f1:.4f}")
print(f"    AUC       : {auc:.4f}")

print(f"\n    Rapport détaillé :")
print(classification_report(y_test, preds,
                             target_names=["0 - Stable", "1 - Évolution"]))

# --- Matrice de confusion ---
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues', linewidths=.5,
    xticklabels=["Stable", "Évolution"],
    yticklabels=["Stable", "Évolution"]
)
plt.title("Matrice de confusion — XGBoost (Stable vs Évolution)")
plt.xlabel("Prédictions")
plt.ylabel("Vérités terrain")
plt.tight_layout()
plt.show()

# --- Courbe ROC ---
fpr, tpr, _ = roc_curve(y_test, proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='steelblue', lw=2, label=f'AUC = {auc:.4f}')
plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.xlabel("Taux faux positifs")
plt.ylabel("Taux vrais positifs")
plt.title("Courbe ROC — XGBoost (Stable vs Évolution)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# --- Scores CV par fold (visualisation) ---
folds = range(1, 6)
plt.figure(figsize=(8, 4))
plt.plot(folds, cv_results['test_accuracy'], 'o-', label='Accuracy')
plt.plot(folds, cv_results['test_f1'],       's-', label='F1')
plt.plot(folds, cv_results['test_roc_auc'],  '^-', label='AUC')
plt.axhline(cv_results['test_roc_auc'].mean(), color='grey', linestyle='--', alpha=0.5)
plt.xlabel("Fold")
plt.ylabel("Score")
plt.title("Scores par fold — Validation croisée")
plt.legend()
plt.tight_layout()
plt.show()
