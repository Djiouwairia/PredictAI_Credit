# ============================================
# INTERFACE GRADIO AMÉLIORÉE - PRÉDICTION DE PRÊTS
# ============================================

import gradio as gr
import joblib
import pandas as pd
import numpy as np
import warnings
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
warnings.filterwarnings('ignore')

print("="*60)
print("🚀 DÉMARRAGE DE L'INTERFACE GRADIO AMÉLIORÉE")
print("="*60)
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
    # Pour la démo, on continue sans quitter
    model = None
    scaler = None
    feature_columns = None


def create_gauge_chart(value, title, color):
    """Crée un graphique de jauge pour afficher les probabilités"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title, 'font': {'size': 20}},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#ffebee'},
                {'range': [50, 75], 'color': '#fff9c4'},
                {'range': [75, 100], 'color': '#e8f5e9'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor = "white",
        font = {'color': "darkblue", 'family': "Arial"},
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig

def create_risk_analysis(data_dict):
    """Crée un graphique radar pour l'analyse de risque"""
    categories = ['Revenus', 'Historique Crédit', 'Montant Prêt', 'Durée', 'Stabilité']
    
    # Calculer les scores (normalisés sur 100)
    total_income = data_dict['TotalIncome']
    income_score = min(100, (total_income / 10000) * 100)
    credit_score = data_dict['Credit_History'] * 100
    loan_score = max(0, 100 - (data_dict['LoanAmount'] / 500) * 100)
    term_score = max(0, 100 - (data_dict['Loan_Amount_Term'] / 480) * 100)
    stability_score = (data_dict['Married'] * 40 + data_dict['Education'] * 30 + 
                      (1 - data_dict['Self_Employed']) * 30)
    
    values = [income_score, credit_score, loan_score, term_score, stability_score]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Profil du Demandeur',
        line=dict(color='#2196F3', width=3),
        fillcolor='rgba(33, 150, 243, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=10)
            ),
            angularaxis=dict(tickfont=dict(size=12))
        ),
        showlegend=True,
        title="Analyse de Risque Multi-critères",
        height=400,
        margin=dict(l=80, r=80, t=100, b=80)
    )
    
    return fig

def create_comparison_chart(applicant_income, coapplicant_income, loan_amount):
    """Crée un graphique de comparaison revenus/prêt"""
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Revenus',
        x=['Demandeur', 'Co-demandeur', 'Total'],
        y=[applicant_income, coapplicant_income, applicant_income + coapplicant_income],
        marker_color=['#4CAF50', '#8BC34A', '#CDDC39'],
        text=[f'{applicant_income}€', f'{coapplicant_income}€', 
              f'{applicant_income + coapplicant_income}€'],
        textposition='outside'
    ))
    
    fig.add_trace(go.Scatter(
        name='Montant Prêt',
        x=['Demandeur', 'Co-demandeur', 'Total'],
        y=[loan_amount, loan_amount, loan_amount],
        mode='lines+markers',
        line=dict(color='#F44336', width=3, dash='dash'),
        marker=dict(size=10)
    ))
    
    fig.update_layout(
        title="Comparaison Revenus vs Montant du Prêt",
        xaxis_title="Catégorie",
        yaxis_title="Montant (€)",
        barmode='group',
        height=400,
        showlegend=True,
        hovermode='x unified'
    )
    
    return fig

def create_timeline_chart(loan_amount, loan_term):
    """Crée un graphique d'amortissement simplifié"""
    months = np.arange(0, loan_term + 1, loan_term // 12)
    remaining = [loan_amount * (1 - (m / loan_term)) for m in months]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=months,
        y=remaining,
        mode='lines+markers',
        name='Montant Restant',
        line=dict(color='#FF9800', width=3),
        fill='tozeroy',
        fillcolor='rgba(255, 152, 0, 0.2)'
    ))
    
    fig.update_layout(
        title="Projection d'Amortissement Simplifié",
        xaxis_title="Mois",
        yaxis_title="Montant Restant (€)",
        height=350,
        hovermode='x'
    )
    
    return fig

# ============================================
# FONCTION DE PRÉDICTION AMÉLIORÉE
# ============================================

def predict_loan_approval(gender, married, dependents, education, self_employed,
                         applicant_income, coapplicant_income, loan_amount,
                         loan_term, credit_history, property_area):
    """Fonction principale de prédiction avec visualisations"""
    
    try:
        if model is None:
            return (
                "⚠️ **Mode Démo** - Modèle non chargé\n\nVeuillez charger le modèle pour des prédictions réelles.",
                None, None, None, None
            )
        
        # Créer les données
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
        
        # Feature Engineering
        total_income = applicant_income + coapplicant_income
        data['TotalIncome'] = total_income
        data['LoanAmount_log'] = np.log(loan_amount + 1)
        data['TotalIncome_log'] = np.log(total_income + 1)
        data['EMI'] = loan_amount / loan_term if loan_term > 0 else 0
        
        # Encodage One-Hot
        data['Property_Area_Semiurban'] = 1 if property_area == 'Semiurban' else 0
        data['Property_Area_Urban'] = 1 if property_area == 'Urban' else 0
        data['Dependents_1'] = 1 if dependents == '1' else 0
        data['Dependents_2'] = 1 if dependents == '2' else 0
        data['Dependents_3+'] = 1 if dependents == '3+' else 0
        
        # Créer DataFrame
        df_input = pd.DataFrame([data])
        
        for col in feature_columns:
            if col not in df_input.columns:
                df_input[col] = 0
        
        df_input = df_input[feature_columns]
        
        # Prédiction
        input_scaled = scaler.transform(df_input)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Résultat
        if prediction == 1:
            result = "✅ PRÊT APPROUVÉ"
            emoji = "🎉"
            confidence = probability[1] * 100
            gauge_color = "#4CAF50"
        else:
            result = "❌ PRÊT REFUSÉ"
            emoji = "😔"
            confidence = probability[0] * 100
            gauge_color = "#F44336"
        
        # Message détaillé avec HTML/CSS
        output_message = f"""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; color: white; margin-bottom: 20px;">
            <h1 style="font-size: 2.5em; margin: 10px 0;">{emoji} {result} {emoji}</h1>
            <h2 style="font-size: 1.5em; margin: 5px 0;">Confiance : {confidence:.1f}%</h2>
            <p style="font-size: 1.1em; opacity: 0.9;">Analyse effectuée le {datetime.now().strftime('%d/%m/%Y à %H:%M')}</p>
        </div>
        
        <div style="background: #f5f5f5; padding: 20px; border-radius: 10px; margin: 15px 0;">
            <h3 style="color: #333; border-bottom: 2px solid #667eea; padding-bottom: 10px;">📋 Résumé de la Demande</h3>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-top: 15px;">
                <div style="background: white; padding: 15px; border-radius: 8px; border-left: 4px solid #4CAF50;">
                    <strong>💰 Revenu Total</strong><br/>
                    <span style="font-size: 1.3em; color: #4CAF50;">{total_income:,.0f} €</span>
                </div>
                <div style="background: white; padding: 15px; border-radius: 8px; border-left: 4px solid #2196F3;">
                    <strong>🏦 Montant Prêt</strong><br/>
                    <span style="font-size: 1.3em; color: #2196F3;">{loan_amount:,.0f} €</span>
                </div>
                <div style="background: white; padding: 15px; border-radius: 8px; border-left: 4px solid #FF9800;">
                    <strong>📅 Durée</strong><br/>
                    <span style="font-size: 1.3em; color: #FF9800;">{loan_term} mois</span>
                </div>
                <div style="background: white; padding: 15px; border-radius: 8px; border-left: 4px solid #9C27B0;">
                    <strong>💳 EMI Mensuel</strong><br/>
                    <span style="font-size: 1.3em; color: #9C27B0;">{data['EMI']:.2f} €</span>
                </div>
            </div>
        </div>
        
        <div style="background: {'#e8f5e9' if prediction == 1 else '#ffebee'}; padding: 20px; border-radius: 10px; margin: 15px 0;">
            <h3 style="color: #333;">💡 Recommandations</h3>
            <p style="font-size: 1.1em; line-height: 1.6;">
        """
        
        if prediction == 1:
            output_message += """
                ✅ <strong>Félicitations !</strong> Le profil répond aux critères d'approbation.<br/>
                • Ratio dette/revenu favorable<br/>
                • Historique de crédit satisfaisant<br/>
                • Capacité de remboursement suffisante
            """
        else:
            output_message += "<strong>Points à améliorer :</strong><br/>"
            if credit_history == 0:
                output_message += "   🔴 Améliorer l'historique de crédit (facteur critique)<br/>"
            if total_income < 5000:
                output_message += "   🟡 Augmenter les revenus totaux<br/>"
            if loan_amount > total_income * 3:
                output_message += "   🟠 Réduire le montant du prêt demandé<br/>"
        
        output_message += "</p></div>"
        
        # Créer les graphiques
        gauge_fig = create_gauge_chart(confidence, "Score de Confiance", gauge_color)
        risk_fig = create_risk_analysis(data)
        comparison_fig = create_comparison_chart(applicant_income, coapplicant_income, loan_amount)
        timeline_fig = create_timeline_chart(loan_amount, loan_term)
        
        return output_message, gauge_fig, risk_fig, comparison_fig, timeline_fig
        
    except Exception as e:
        error_msg = f"""
        <div style="background: #ffebee; padding: 20px; border-radius: 10px; border-left: 4px solid #f44336;">
            <h3 style="color: #c62828;">❌ Erreur</h3>
            <p>{str(e)}</p>
            <p><em>Veuillez vérifier les valeurs saisies.</em></p>
        </div>
        """
        return error_msg, None, None, None, None

# ============================================
# EXEMPLES
# ============================================

examples = [
    ["Male", "Yes", "0", "Graduate", "No", 5000, 1500, 150, 360, 1, "Urban"],
    ["Female", "Yes", "2", "Graduate", "Yes", 4000, 3000, 200, 360, 1, "Semiurban"],
    ["Male", "No", "0", "Not Graduate", "No", 3000, 0, 100, 360, 0, "Rural"],
    ["Female", "No", "1", "Graduate", "No", 2500, 0, 150, 180, 1, "Urban"],
    ["Male", "Yes", "3+", "Graduate", "Yes", 8000, 2000, 300, 360, 1, "Urban"]
]

# ============================================
# INTERFACE GRADIO
# ============================================

custom_css = """
.gradio-container {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}
.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 40px;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 30px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
}
.input-section {
    background: #f8f9fa;
    padding: 20px;
    border-radius: 10px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
}
/* Layout spécifique pour le champ Genre : label à gauche, options empilées à droite */
.gender-row {
    display: grid;
    grid-template-columns: 120px 1fr;
    align-items: start;
    gap: 10px;
}
/* Cacher le titre/label natif rendu par Gradio pour ce composant (ex: 'Bouton radio') */
.gender-row .label,
.gender-row .component-title,
.gender-row .gradio-label,
.gender-row .component__title {
    display: none !important;
}
/* Forcer les options en colonne et enlever le style 'pill' par défaut */
.gender-row .gradio-radio,
.gender-row .gradio-radios {
    display: flex !important;
    flex-direction: column !important;
    gap: 6px !important;
    align-items: flex-start !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
}
/* Option individuelle — rendre le label block et discret */
.gender-row .gradio-radio .gradio-radio-option,
.gender-row .gradio-radio label {
    display: block !important;
    padding: 6px 10px !important;
    border-radius: 6px !important;
    cursor: pointer !important;
    margin: 0 !important;
    color: #111 !important;
    background: transparent !important;
    border: 1px solid transparent !important;
}
/* Masquer le cercle du radio mais garder l'input accessible pour clavier/screen readers */
.gender-row .gradio-radio input[type="radio"],
.gender-row input[type="radio"] {
    position: absolute !important;
    left: -9999px !important;
    width: 1px !important;
    height: 1px !important;
    opacity: 0 !important;
}
/* Style pour l'option sélectionnée — plusieurs sélecteurs pour compatibilité */
.gender-row .gradio-radio .gradio-radio-option[aria-checked="true"],
.gender-row .gradio-radio .gradio-radio-option:has(input:checked),
.gender-row .gradio-radio input[type="radio"]:checked + span,
.gender-row .gradio-radio input[type="radio"]:checked + label > span {
    background: #eef2ff !important;
    border-color: #667eea !important;
    color: #111 !important;
    font-weight: 600 !important;
}
"""

# Créer l'interface
with gr.Blocks(css=custom_css, theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="purple")) as interface:
    
    gr.HTML("""
        <div class="main-header">
            <h1 style="font-size: 3em; margin: 0;">🏦 Smart Loan Predictor</h1>
            <p style="font-size: 1.3em; margin-top: 10px; opacity: 0.95;">
                Système de Prédiction Intelligent Alimenté par IA
            </p>
            <p style="opacity: 0.9; margin-top: 15px;">
                ⚡ Analyse instantanée • 📊 Visualisations interactives • 🎯 Précision optimale
            </p>
        </div>
    """)
    
    with gr.Tabs():
        with gr.Tab("🔮 Prédiction", id=1):
            with gr.Row():
                with gr.Column(scale=1, elem_classes="input-section"):
                    gr.Markdown("### 👤 **Informations Personnelles**")
                    with gr.Row(elem_classes="gender-row"):
                        gr.Markdown("**Genre**")
                        # Radio sans label (le label est fourni via la colonne de gauche)
                        gender = gr.Radio(["Male", "Female"], label=None, value="Male", interactive=True)
                    married = gr.Radio(["Yes", "No"], label="Statut Matrimonial", value="Yes")
                    dependents = gr.Radio(["0", "1", "2", "3+"], label="Personnes à Charge", value="0")
                    education = gr.Radio(["Graduate", "Not Graduate"], label="Éducation", value="Graduate")
                    self_employed = gr.Radio(["Yes", "No"], label="Indépendant", value="No")
                
                with gr.Column(scale=1, elem_classes="input-section"):
                    gr.Markdown("### 💰 **Informations Financières**")
                    applicant_income = gr.Slider(0, 20000, value=5000, step=100, label="Revenu Demandeur (€)")
                    coapplicant_income = gr.Slider(0, 15000, value=0, step=100, label="Revenu Co-demandeur (€)")
                    loan_amount = gr.Slider(10, 700, value=150, step=10, label="Montant Prêt (k€)")
                    loan_term = gr.Slider(12, 480, value=360, step=12, label="Durée (mois)")
                    credit_history = gr.Radio([1, 0], label="Historique Crédit", value=1, type="index",
                                             info="1=Bon, 0=Mauvais")
                    property_area = gr.Radio(["Urban", "Semiurban", "Rural"], label="Zone Propriété", value="Urban")
            
            with gr.Row():
                predict_btn = gr.Button("🚀 Analyser la Demande", variant="primary", size="lg", scale=2)
                clear_btn = gr.Button("🔄 Réinitialiser", variant="secondary", size="lg", scale=1)
            
            output = gr.HTML(label="Résultat")
            
            with gr.Row():
                with gr.Column(scale=1):
                    gauge_plot = gr.Plot(label="Score de Confiance")
                with gr.Column(scale=1):
                    risk_plot = gr.Plot(label="Analyse Multi-critères")
            
            with gr.Row():
                with gr.Column(scale=1):
                    comparison_plot = gr.Plot(label="Comparaison Financière")
                with gr.Column(scale=1):
                    timeline_plot = gr.Plot(label="Projection d'Amortissement")
        
        with gr.Tab("💡 Exemples", id=2):
            gr.Markdown("### Testez avec ces profils types")
            gr.Examples(
                examples=examples,
                inputs=[gender, married, dependents, education, self_employed,
                       applicant_income, coapplicant_income, loan_amount,
                       loan_term, credit_history, property_area],
                outputs=[output, gauge_plot, risk_plot, comparison_plot, timeline_plot],
                fn=predict_loan_approval,
                cache_examples=False
            )
        
        with gr.Tab("ℹ️ À Propos", id=3):
            gr.Markdown("""
            ## 🎯 À propos de Smart Loan Predictor
            
            ### 🤖 Technologie
            Ce système utilise des algorithmes de Machine Learning avancés pour analyser les demandes de prêt 
            et fournir des prédictions fiables basées sur de multiples critères.
            
            ### 📊 Facteurs d'Analyse
            - **Historique de Crédit** : Le facteur le plus déterminant
            - **Revenus Totaux** : Capacité de remboursement
            - **Ratio Prêt/Revenu** : Endettement relatif
            - **Stabilité** : Situation matrimoniale et professionnelle
            - **Zone Géographique** : Facteur de risque contextuel
            
            ### 🎨 Fonctionnalités
            - ✨ Interface moderne et intuitive
            - 📈 Visualisations interactives en temps réel
            - 🎯 Analyse multi-critères détaillée
            - 💡 Recommandations personnalisées
            - ⚡ Résultats instantanés
            
            ### ⚠️ Disclaimer
            Cette application est à but éducatif et de démonstration. Les prédictions ne constituent pas 
            des décisions financières officielles.
            
            ---
            
            **Développé ....**  
            *Propulsé par Python, Gradio, Plotly et Machine Learning*
            """)
    
    # Événements
    predict_btn.click(
        fn=predict_loan_approval,
        inputs=[gender, married, dependents, education, self_employed,
                applicant_income, coapplicant_income, loan_amount,
                loan_term, credit_history, property_area],
        outputs=[output, gauge_plot, risk_plot, comparison_plot, timeline_plot]
    )
    
    clear_btn.click(
        fn=lambda: [None] * 16,
        outputs=[gender, married, dependents, education, self_employed,
                 applicant_income, coapplicant_income, loan_amount,
                 loan_term, credit_history, property_area,
                 output, gauge_plot, risk_plot, comparison_plot, timeline_plot]
    )

print("✅ Interface Gradio améliorée créée avec succès")

# ============================================
# LANCEMENT
# ============================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🎨 LANCEMENT DE L'INTERFACE AMÉLIORÉE")
    print("="*60)
    interface.launch(
        share=True,
        debug=True,
        show_error=True,
        server_name="0.0.0.0",
        server_port=7860
    )