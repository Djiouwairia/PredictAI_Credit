# ============================================
# INTERFACE GRADIO - PRÉDICTION DE PRÊTS
# ============================================

"""
Ce fichier contient l'interface Gradio pour la prédiction
d'approbation de prêts. Exécutez ce code après avoir entraîné
vos modèles avec le notebook principal.
"""

import gradio as gr
import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🚀 DÉMARRAGE DE L'INTERFACE GRADIO")
print("="*60)

# ============================================
# CHARGEMENT DU MODÈLE ET DU SCALER
# ============================================

try:
    model = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    print("✅ Modèle, scaler et colonnes chargés avec succès")
except Exception as e:
    print(f"❌ Erreur lors du chargement : {e}")
    print("⚠️ Assurez-vous d'avoir exécuté le notebook principal d'abord !")
    exit()

# ============================================
# FONCTION DE PRÉDICTION
# ============================================

def predict_loan_approval(gender, married, dependents, education, self_employed,
                         applicant_income, coapplicant_income, loan_amount,
                         loan_term, credit_history, property_area):
    """
    Fonction principale de prédiction pour l'interface Gradio
    
    Args:
        gender: Genre du demandeur
        married: Statut matrimonial
        dependents: Nombre de personnes à charge
        education: Niveau d'éducation
        self_employed: Statut d'emploi
        applicant_income: Revenu du demandeur
        coapplicant_income: Revenu du co-demandeur
        loan_amount: Montant du prêt demandé
        loan_term: Durée du prêt en mois
        credit_history: Historique de crédit
        property_area: Zone de propriété
    
    Returns:
        str: Résultat de la prédiction avec la probabilité
    """
    
    try:
        # Créer un dictionnaire avec les données de base
        data = {
            'Gender': 1 if gender == 'Male' else 0,
            'Married': 1 if married == 'Yes' else 0,
            'Education': 1 if education == 'Graduate' else 0,
            'Self_Employed': 1 if self_employed == 'Yes' else 0,
            'ApplicantIncome': applicant_income,
            'CoapplicantIncome': coapplicant_income,
            'LoanAmount': loan_amount,
            'Loan_Amount_Term': loan_term,
            'Credit_History': float(credit_history)
        }
        
        # Feature Engineering (créer les mêmes features que pendant l'entraînement)
        total_income = applicant_income + coapplicant_income
        data['TotalIncome'] = total_income
        data['LoanAmount_log'] = np.log(loan_amount + 1)
        data['TotalIncome_log'] = np.log(total_income + 1)
        data['EMI'] = loan_amount / loan_term if loan_term > 0 else 0
        
        # Encodage One-Hot pour Property_Area
        data['Property_Area_Semiurban'] = 1 if property_area == 'Semiurban' else 0
        data['Property_Area_Urban'] = 1 if property_area == 'Urban' else 0
        
        # Encodage One-Hot pour Dependents
        data['Dependents_1'] = 1 if dependents == '1' else 0
        data['Dependents_2'] = 1 if dependents == '2' else 0
        data['Dependents_3+'] = 1 if dependents == '3+' else 0
        
        # Créer un DataFrame
        df_input = pd.DataFrame([data])
        
        # Réorganiser les colonnes pour correspondre à l'ordre d'entraînement
        # Ajouter les colonnes manquantes avec des valeurs 0
        for col in feature_columns:
            if col not in df_input.columns:
                df_input[col] = 0
        
        # Garder seulement les colonnes nécessaires dans le bon ordre
        df_input = df_input[feature_columns]
        
        # Normaliser les données
        input_scaled = scaler.transform(df_input)
        
        # Faire la prédiction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Préparer le résultat
        if prediction == 1:
            result = "✅ PRÊT APPROUVÉ"
            emoji = "🎉"
            color = "green"
            confidence = probability[1] * 100
        else:
            result = "❌ PRÊT REFUSÉ"
            emoji = "😔"
            color = "red"
            confidence = probability[0] * 100
        
        # Créer un message détaillé
        output_message = f"""
        {emoji} **{result}** {emoji}
        
        📊 **Confiance de la prédiction : {confidence:.2f}%**
        
        📋 **Résumé de la demande :**
        - Revenu total : {total_income:,.0f} €
        - Montant du prêt : {loan_amount:,.0f} €
        - Durée : {loan_term} mois
        - EMI estimé : {data['EMI']:.2f} €/mois
        - Historique de crédit : {'✅ Bon' if credit_history == 1 else '❌ Mauvais'}
        
        💡 **Recommandation :**
        """
        
        if prediction == 1:
            output_message += "Le profil du demandeur répond aux critères d'approbation."
        else:
            output_message += "Le profil ne répond pas aux critères. Suggestions d'amélioration :\n"
            if credit_history == 0:
                output_message += "   • Améliorer l'historique de crédit\n"
            if total_income < 5000:
                output_message += "   • Augmenter les revenus totaux\n"
            if loan_amount > total_income * 3:
                output_message += "   • Réduire le montant du prêt demandé\n"
        
        return output_message
        
    except Exception as e:
        return f"❌ Erreur lors de la prédiction : {str(e)}\n\nVeuillez vérifier les valeurs saisies."


# ============================================
# EXEMPLES DE DÉMONSTRATION
# ============================================

examples = [
    # Exemple 1 : Profil idéal (devrait être approuvé)
    ["Male", "Yes", "0", "Graduate", "No", 5000, 1500, 150, 360, 1, "Urban"],
    
    # Exemple 2 : Bon profil avec co-demandeur (devrait être approuvé)
    ["Female", "Yes", "2", "Graduate", "Yes", 4000, 3000, 200, 360, 1, "Semiurban"],
    
    # Exemple 3 : Mauvais historique crédit (risque de refus)
    ["Male", "No", "0", "Not Graduate", "No", 3000, 0, 100, 360, 0, "Rural"],
    
    # Exemple 4 : Revenus faibles (risque de refus)
    ["Female", "No", "1", "Graduate", "No", 2500, 0, 150, 180, 1, "Urban"],
    
    # Exemple 5 : Prêt élevé avec bons revenus (devrait être approuvé)
    ["Male", "Yes", "3+", "Graduate", "Yes", 8000, 2000, 300, 360, 1, "Urban"]
]


# ============================================
# CRÉATION DE L'INTERFACE GRADIO
# ============================================

print("\n🎨 Création de l'interface Gradio...")

# Style CSS personnalisé
custom_css = """
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.output-markdown {
    font-size: 16px;
    line-height: 1.6;
}
"""

# Créer l'interface
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as interface:
    
    # En-tête
    gr.Markdown("""
    # 🏦 Système de Prédiction d'Approbation de Prêts
    ### Powered by Machine Learning
    
    Cette application utilise un modèle de Machine Learning pour prédire si une demande de prêt sera approuvée ou refusée.
    Remplissez les informations ci-dessous pour obtenir une prédiction instantanée.
    
    ---
    """)
    
    # Section d'entrée des données
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 👤 Informations Personnelles")
            
            gender = gr.Radio(
                choices=["Male", "Female"],
                label="Genre",
                value="Male"
            )
            
            married = gr.Radio(
                choices=["Yes", "No"],
                label="Statut Matrimonial",
                value="Yes"
            )
            
            dependents = gr.Radio(
                choices=["0", "1", "2", "3+"],
                label="Nombre de Personnes à Charge",
                value="0"
            )
            
            education = gr.Radio(
                choices=["Graduate", "Not Graduate"],
                label="Niveau d'Éducation",
                value="Graduate"
            )
            
            self_employed = gr.Radio(
                choices=["Yes", "No"],
                label="Travailleur Indépendant",
                value="No"
            )
        
        with gr.Column():
            gr.Markdown("### 💰 Informations Financières")
            
            applicant_income = gr.Number(
                label="Revenu du Demandeur (€)",
                value=5000,
                minimum=0
            )
            
            coapplicant_income = gr.Number(
                label="Revenu du Co-demandeur (€)",
                value=0,
                minimum=0
            )
            
            loan_amount = gr.Number(
                label="Montant du Prêt Demandé (€ en milliers)",
                value=150,
                minimum=1
            )
            
            loan_term = gr.Number(
                label="Durée du Prêt (mois)",
                value=360,
                minimum=12,
                maximum=480
            )
            
            credit_history = gr.Radio(
                choices=[1, 0],
                label="Historique de Crédit (1=Bon, 0=Mauvais)",
                value=1,
                type="index"
            )
            
            property_area = gr.Radio(
                choices=["Urban", "Semiurban", "Rural"],
                label="Zone de Propriété",
                value="Urban"
            )
    
    # Boutons d'action
    with gr.Row():
        predict_btn = gr.Button("🔮 Prédire l'Approbation", variant="primary", size="lg")
        clear_btn = gr.Button("🗑️ Effacer", variant="secondary", size="lg")
    
    # Zone de résultat
    gr.Markdown("### 📊 Résultat de la Prédiction")
    output = gr.Markdown(label="Résultat")
    
    # Exemples pré-définis
    gr.Markdown("---")
    gr.Markdown("### 💡 Exemples de Tests")
    gr.Examples(
        examples=examples,
        inputs=[gender, married, dependents, education, self_employed,
                applicant_income, coapplicant_income, loan_amount,
                loan_term, credit_history, property_area],
        outputs=output,
        fn=predict_loan_approval,
        cache_examples=False
    )
    
    # Informations supplémentaires
    gr.Markdown("""
    ---
    ### ℹ️ Informations sur le Modèle
    
    Ce système utilise un modèle de Machine Learning entraîné sur des données historiques de demandes de prêt.
    
    **Facteurs clés influençant la décision :**
    - 📊 Historique de crédit (facteur le plus important)
    - 💵 Revenus totaux (demandeur + co-demandeur)
    - 🏠 Montant du prêt demandé
    - 🎓 Niveau d'éducation
    - 📍 Zone de propriété
    
    **Note :** Cette prédiction est à titre indicatif uniquement et ne constitue pas une décision finale.
    
    ---
    **Développé par : UASZ AI Community**
    """)
    
    # Événements
    predict_btn.click(
        fn=predict_loan_approval,
        inputs=[gender, married, dependents, education, self_employed,
                applicant_income, coapplicant_income, loan_amount,
                loan_term, credit_history, property_area],
        outputs=output
    )
    
    clear_btn.click(
        fn=lambda: [None] * 11,
        inputs=None,
        outputs=[gender, married, dependents, education, self_employed,
                 applicant_income, coapplicant_income, loan_amount,
                 loan_term, credit_history, property_area]
    )

print("✅ Interface Gradio créée avec succès")

# ============================================
# LANCEMENT DE L'INTERFACE
# ============================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 LANCEMENT DE L'INTERFACE...")
    print("="*60)
    print("\n⏳ Veuillez patienter quelques secondes...")
    print("\n📱 L'interface va s'ouvrir automatiquement dans votre navigateur")
    print("🌐 Si elle ne s'ouvre pas, utilisez l'URL affichée ci-dessous")
    print("\n💡 Pour arrêter le serveur : Appuyez sur Ctrl+C")
    print("\n" + "="*60 + "\n")
    
    # Lancer l'interface
    interface.launch(
        share=True,           # Créer un lien public (valable 72h)
        debug=True,           # Mode debug
        show_error=True,      # Afficher les erreurs
        server_name="0.0.0.0", # Accessible depuis n'importe quelle IP
        server_port=7860      # Port par défaut
    )