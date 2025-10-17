# ============================================
# PROJET : Prédiction d'Approbation de Prêts
# Auteur : [Votre Nom]
# Date : Octobre 2025
# ============================================

"""
Ce notebook contient l'implémentation complète du projet de prédiction
d'approbation de prêts avec Machine Learning et interface Gradio.
"""

# ============================================
# PARTIE 1 : IMPORTS ET CONFIGURATION
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Métriques
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report,
                            ConfusionMatrixDisplay)

# Autres
import joblib

# Configuration des graphiques
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("✅ Tous les modules importés avec succès !\n")


# ============================================
# PARTIE 2 : CHARGEMENT DES DONNÉES
# ============================================

print("="*50)
print("PARTIE 2 : CHARGEMENT DES DONNÉES")
print("="*50)

# URL du dataset
url = "https://raw.githubusercontent.com/dphi-official/Datasets/master/Loan_Data/loan_train.csv"

try:
    df = pd.read_csv(url)
    print("✅ Dataset chargé depuis l'URL")
except:
    print("⚠️ Impossible de charger depuis l'URL. Veuillez télécharger manuellement.")
    # Alternative : charger depuis un fichier local
    # df = pd.read_csv('loan_data.csv')

print(f"\n📊 Dimensions du dataset : {df.shape[0]} lignes x {df.shape[1]} colonnes")
print("\n🔍 Aperçu des données :")
print(df.head())

print("\n📋 Informations sur les colonnes :")
print(df.info())

print("\n📈 Statistiques descriptives :")
print(df.describe())


# ============================================
# PARTIE 3 : EXPLORATION DES DONNÉES (EDA)
# ============================================

print("\n" + "="*50)
print("PARTIE 3 : EXPLORATION DES DONNÉES")
print("="*50)

# Vérifier les valeurs manquantes
print("\n❓ Valeurs manquantes par colonne :")
missing_values = df.isnull().sum()
missing_percent = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Valeurs Manquantes': missing_values,
    'Pourcentage': missing_percent
})
print(missing_df[missing_df['Valeurs Manquantes'] > 0].sort_values('Valeurs Manquantes', ascending=False))

# Distribution de la variable cible
print("\n🎯 Distribution de la variable cible (Loan_Status) :")
print(df['Loan_Status'].value_counts())
# Code Corrigé (Ligne 99)
print(f"\nPourcentage d'approbation : {(df['Loan_Status'].value_counts()[1] / len(df)) * 100:.2f}%")

# Visualisations
print("\n📊 Création des visualisations...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Analyse Exploratoire des Données', fontsize=16, fontweight='bold')

# 1. Distribution Loan Status
df['Loan_Status'].value_counts().plot(kind='bar', ax=axes[0,0], color=['#2ecc71', '#e74c3c'])
axes[0,0].set_title('Distribution des Approbations', fontweight='bold')
axes[0,0].set_xlabel('Statut du Prêt (Y=Approuvé, N=Refusé)')
axes[0,0].set_ylabel('Nombre de demandes')
axes[0,0].tick_params(rotation=0)

# 2. Distribution des revenus
axes[0,1].hist(df['ApplicantIncome'], bins=50, color='#3498db', alpha=0.7, edgecolor='black')
axes[0,1].set_title('Distribution des Revenus du Demandeur', fontweight='bold')
axes[0,1].set_xlabel('Revenu')
axes[0,1].set_ylabel('Fréquence')

# 3. Education vs Loan Status
pd.crosstab(df['Education'], df['Loan_Status']).plot(kind='bar', ax=axes[0,2], color=['#e74c3c', '#2ecc71'])
axes[0,2].set_title('Niveau Education vs Approbation', fontweight='bold')
axes[0,2].set_xlabel('Niveau Education')
axes[0,2].set_ylabel('Nombre')
axes[0,2].legend(['Refusé', 'Approuvé'])
axes[0,2].tick_params(rotation=45)

# 4. Credit History vs Loan Status
pd.crosstab(df['Credit_History'], df['Loan_Status']).plot(kind='bar', ax=axes[1,0], color=['#e74c3c', '#2ecc71'])
axes[1,0].set_title('Historique Crédit vs Approbation', fontweight='bold')
axes[1,0].set_xlabel('Historique Crédit (0=Mauvais, 1=Bon)')
axes[1,0].set_ylabel('Nombre')
axes[1,0].legend(['Refusé', 'Approuvé'])
axes[1,0].tick_params(rotation=0)

# 5. Distribution LoanAmount
axes[1,1].hist(df['LoanAmount'].dropna(), bins=50, color='#9b59b6', alpha=0.7, edgecolor='black')
axes[1,1].set_title('Distribution du Montant du Prêt', fontweight='bold')
axes[1,1].set_xlabel('Montant du Prêt')
axes[1,1].set_ylabel('Fréquence')

# 6. Property Area vs Loan Status
pd.crosstab(df['Property_Area'], df['Loan_Status']).plot(kind='bar', ax=axes[1,2], color=['#e74c3c', '#2ecc71'])
axes[1,2].set_title('Zone de Propriété vs Approbation', fontweight='bold')
axes[1,2].set_xlabel('Zone')
axes[1,2].set_ylabel('Nombre')
axes[1,2].legend(['Refusé', 'Approuvé'])
axes[1,2].tick_params(rotation=45)

plt.tight_layout()
plt.savefig('exploration_complete.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Visualisations sauvegardées dans 'exploration_complete.png'")

# Matrice de corrélation
print("\n🔗 Création de la matrice de corrélation...")
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlation_matrix = df[numeric_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Matrice de Corrélation des Variables Numériques', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Matrice de corrélation sauvegardée dans 'correlation_matrix.png'")


# ============================================
# PARTIE 4 : PRÉTRAITEMENT DES DONNÉES
# ============================================

print("\n" + "="*50)
print("PARTIE 4 : PRÉTRAITEMENT DES DONNÉES")
print("="*50)

# Copie pour préserver les données originales
df_clean = df.copy()

# 4.1 Gestion des valeurs manquantes
print("\n🧹 Gestion des valeurs manquantes...")

# Variables catégorielles : remplir avec le mode
categorical_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Loan_Amount_Term', 'Credit_History']

for col in categorical_cols:
    if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
        mode_value = df_clean[col].mode()[0]
        df_clean[col].fillna(mode_value, inplace=True)
        print(f"  ✓ {col} : {df_clean[col].isnull().sum()} valeurs manquantes restantes")

# Variables numériques : remplir avec la médiane
if df_clean['LoanAmount'].isnull().sum() > 0:
    median_value = df_clean['LoanAmount'].median()
    df_clean['LoanAmount'].fillna(median_value, inplace=True)
    print(f"  ✓ LoanAmount : {df_clean['LoanAmount'].isnull().sum()} valeurs manquantes restantes")

print(f"\n✅ Total valeurs manquantes après traitement : {df_clean.isnull().sum().sum()}")

# 4.2 Détection et gestion des outliers
print("\n🔍 Détection des outliers...")

def remove_outliers_iqr(df, column):
    """Supprime les outliers en utilisant la méthode IQR"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

# Boxplots avant suppression des outliers
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Détection des Outliers', fontsize=14, fontweight='bold')

df_clean.boxplot(column='ApplicantIncome', ax=axes[0])
axes[0].set_title('Revenu Demandeur')
axes[0].set_ylabel('Revenu')

df_clean.boxplot(column='CoapplicantIncome', ax=axes[1])
axes[1].set_title('Revenu Co-demandeur')
axes[1].set_ylabel('Revenu')

df_clean.boxplot(column='LoanAmount', ax=axes[2])
axes[2].set_title('Montant Prêt')
axes[2].set_ylabel('Montant')

plt.tight_layout()
plt.savefig('outliers_detection.png', dpi=300, bbox_inches='tight')
plt.show()

# Suppression des outliers
initial_rows = len(df_clean)
df_clean = remove_outliers_iqr(df_clean, 'ApplicantIncome')
df_clean = remove_outliers_iqr(df_clean, 'LoanAmount')

print(f"✅ Lignes avant : {initial_rows}")
print(f"✅ Lignes après : {len(df_clean)}")
print(f"✅ Outliers supprimés : {initial_rows - len(df_clean)} ({((initial_rows - len(df_clean))/initial_rows)*100:.2f}%)")

# 4.3 Feature Engineering
print("\n🛠️ Feature Engineering...")

df_clean['TotalIncome'] = df_clean['ApplicantIncome'] + df_clean['CoapplicantIncome']
df_clean['LoanAmount_log'] = np.log(df_clean['LoanAmount'] + 1)  # +1 pour éviter log(0)
df_clean['TotalIncome_log'] = np.log(df_clean['TotalIncome'] + 1)
df_clean['EMI'] = df_clean['LoanAmount'] / df_clean['Loan_Amount_Term']

print("✅ Nouvelles features créées :")
print("  - TotalIncome")
print("  - LoanAmount_log")
print("  - TotalIncome_log")
print("  - EMI (Equated Monthly Installment)")

# 4.4 Encodage des variables catégorielles
print("\n🔤 Encodage des variables catégorielles...")

df_encoded = df_clean.copy()

# Label Encoding pour les variables binaires
label_encoder = LabelEncoder()

binary_cols = {
    'Gender': {'Male': 1, 'Female': 0},
    'Married': {'Yes': 1, 'No': 0},
    'Education': {'Graduate': 1, 'Not Graduate': 0},
    'Self_Employed': {'Yes': 1, 'No': 0}
    # 'Loan_Status' est déjà numérique (1 et 0) et ne doit pas être ré-encodé.
}

for col, mapping in binary_cols.items():
    if col in df_encoded.columns:
        df_encoded[col] = df_encoded[col].map(mapping)
        print(f"  ✓ {col} encodé")

# One-Hot Encoding pour les autres variables catégorielles
df_encoded = pd.get_dummies(df_encoded, columns=['Property_Area', 'Dependents'], drop_first=True)

print(f"\n✅ Encodage terminé. Nouvelles dimensions : {df_encoded.shape}")
print(f"✅ Nouvelles colonnes créées : {df_encoded.shape[1] - df_clean.shape[1]}")


# ============================================
# PARTIE 5 : PRÉPARATION POUR LA MODÉLISATION
# ============================================

print("\n" + "="*50)
print("PARTIE 5 : PRÉPARATION POUR LA MODÉLISATION")
print("="*50)

# Le bloc de nettoyage des NaN a été supprimé !

# Supprimer Loan_ID si présent
if 'Loan_ID' in df_encoded.columns:
    df_encoded = df_encoded.drop('Loan_ID', axis=1)

# Séparer features (X) et target (y)
X = df_encoded.drop('Loan_Status', axis=1)
y = df_encoded['Loan_Status']

print(f"\n📊 Features (X) : {X.shape}")
print(f"🎯 Target (y) : {y.shape}")

# Split train/test (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\n✅ Split effectué :")
print(f"  - Train set : {X_train.shape[0]} échantillons ({(X_train.shape[0]/len(X))*100:.1f}%)")
print(f"  - Test set : {X_test.shape[0]} échantillons ({(X_test.shape[0]/len(X))*100:.1f}%)")

# Normalisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✅ Normalisation effectuée avec StandardScaler")
# ============================================
# PARTIE 6 : ENTRAÎNEMENT DES MODÈLES
# ============================================

print("\n" + "="*50)
print("PARTIE 6 : ENTRAÎNEMENT DES MODÈLES")
print("="*50)

# Dictionnaire de modèles
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, 
                             random_state=42, use_label_encoder=False, eval_metric='logloss')
}

# Entraîner tous les modèles
trained_models = {}

for name, model in models.items():
    print(f"\n🔄 Entraînement de {name}...")
    model.fit(X_train_scaled, y_train)
    trained_models[name] = model
    print(f"✅ {name} entraîné avec succès")

print("\n" + "="*50)
print("✅ TOUS LES MODÈLES SONT ENTRAÎNÉS !")
print("="*50)


# ============================================
# PARTIE 7 : ÉVALUATION DES MODÈLES
# ============================================

print("\n" + "="*50)
print("PARTIE 7 : ÉVALUATION DES MODÈLES")
print("="*50)

# Évaluer tous les modèles
results = []

for name, model in trained_models.items():
    print(f"\n📊 Évaluation de {name}...")
    
    # Prédictions
    y_pred = model.predict(X_test_scaled)
    
    # Métriques
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Validation croisée
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    
    results.append({
        'Model': name,
        'Accuracy': round(accuracy * 100, 2),
        'Precision': round(precision * 100, 2),
        'Recall': round(recall * 100, 2),
        'F1-Score': round(f1 * 100, 2),
        'CV Score': round(cv_scores.mean() * 100, 2)
    })
    
    print(f"  ✓ Accuracy: {accuracy*100:.2f}%")
    print(f"  ✓ F1-Score: {f1*100:.2f}%")

# Créer un DataFrame des résultats
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('F1-Score', ascending=False)

print("\n" + "="*50)
print("TABLEAU COMPARATIF DES PERFORMANCES")
print("="*50)
print(results_df.to_string(index=False))
print("="*50)

# Sauvegarder les résultats
results_df.to_csv('model_comparison_results.csv', index=False)
print("\n✅ Résultats sauvegardés dans 'model_comparison_results.csv'")

# Identifier le meilleur modèle
best_model_name = results_df.iloc[0]['Model']
best_model = trained_models[best_model_name]

print(f"\n🏆 MEILLEUR MODÈLE : {best_model_name}")
print(f"   F1-Score : {results_df.iloc[0]['F1-Score']}%")


# ============================================
# PARTIE 8 : VISUALISATION DES RÉSULTATS
# ============================================

print("\n" + "="*50)
print("PARTIE 8 : VISUALISATION DES RÉSULTATS")
print("="*50)

# Graphique comparatif
fig, ax = plt.subplots(figsize=(14, 7))

x = np.arange(len(results_df))
width = 0.15

bars1 = ax.bar(x - width*2, results_df['Accuracy'], width, label='Accuracy', color='#3498db')
bars2 = ax.bar(x - width, results_df['Precision'], width, label='Precision', color='#2ecc71')
bars3 = ax.bar(x, results_df['Recall'], width, label='Recall', color='#f39c12')
bars4 = ax.bar(x + width, results_df['F1-Score'], width, label='F1-Score', color='#e74c3c')
bars5 = ax.bar(x + width*2, results_df['CV Score'], width, label='CV Score', color='#9b59b6')

ax.set_xlabel('Modèles', fontweight='bold', fontsize=12)
ax.set_ylabel('Score (%)', fontweight='bold', fontsize=12)
ax.set_title('Comparaison des Performances des Modèles ML', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax.legend(loc='lower right')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim([0, 100])

# Ajouter les valeurs sur les barres
for bars in [bars1, bars2, bars3, bars4, bars5]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('model_comparison_chart.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Graphique comparatif sauvegardé dans 'model_comparison_chart.png'")

# Matrice de confusion du meilleur modèle
print(f"\n📊 Matrice de confusion pour {best_model_name}...")

y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best)

fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Refusé (0)', 'Approuvé (1)'])
disp.plot(cmap='Blues', ax=ax, values_format='d')
ax.set_title(f'Matrice de Confusion - {best_model_name}', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig('confusion_matrix_best_model.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Matrice de confusion sauvegardée dans 'confusion_matrix_best_model.png'")

# Rapport de classification détaillé
print(f"\n📋 Rapport de classification détaillé - {best_model_name}:")
print("="*50)
print(classification_report(y_test, y_pred_best, target_names=['Refusé (0)', 'Approuvé (1)']))
print("="*50)


# ============================================
# PARTIE 9 : IMPORTANCE DES FEATURES
# ============================================

print("\n" + "="*50)
print("PARTIE 9 : IMPORTANCE DES FEATURES")
print("="*50)

# Feature importance pour Random Forest ou XGBoost
if 'Random Forest' in best_model_name or 'XGBoost' in best_model_name:
    # Obtenir l'importance des features
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\n🔝 Top 10 Features les Plus Importantes :")
    print("="*50)
    print(feature_importance.head(10).to_string(index=False))
    print("="*50)
    
    # Visualiser
    plt.figure(figsize=(10, 8))
    top_features = feature_importance.head(10)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
    
    plt.barh(range(len(top_features)), top_features['Importance'], color=colors)
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Importance', fontweight='bold', fontsize=12)
    plt.ylabel('Features', fontweight='bold', fontsize=12)
    plt.title(f'Top 10 Features les Plus Importantes - {best_model_name}', 
              fontweight='bold', fontsize=14)
    plt.gca().invert_yaxis()
    
    # Ajouter les valeurs sur les barres
    for i, v in enumerate(top_features['Importance']):
        plt.text(v, i, f' {v:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n✅ Graphique d'importance sauvegardé dans 'feature_importance.png'")
else:
    print(f"\n⚠️ {best_model_name} ne supporte pas feature_importances_")


# ============================================
# PARTIE 10 : SAUVEGARDE DU MODÈLE
# ============================================

print("\n" + "="*50)
print("PARTIE 10 : SAUVEGARDE DU MODÈLE")
print("="*50)

# Sauvegarder le meilleur modèle et le scaler
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(X.columns.tolist(), 'feature_columns.pkl')

print(f"✅ Meilleur modèle ({best_model_name}) sauvegardé dans 'best_model.pkl'")
print("✅ Scaler sauvegardé dans 'scaler.pkl'")
print("✅ Colonnes features sauvegardées dans 'feature_columns.pkl'")

print("\n" + "="*50)
print("🎉 PROJET TERMINÉ AVEC SUCCÈS !")
print("="*50)
print("\nFichiers générés :")
print("  1. exploration_complete.png")
print("  2. correlation_matrix.png")
print("  3. outliers_detection.png")
print("  4. model_comparison_results.csv")
print("  5. model_comparison_chart.png")
print("  6. confusion_matrix_best_model.png")
print("  7. feature_importance.png")
print("  8. best_model.pkl")
print("  9. scaler.pkl")
print("  10. feature_columns.pkl")

print("\n📝 Prochaine étape : Créer l'interface Gradio !")
print("Exécutez le code de l'interface dans un fichier séparé.")
print("="*50)