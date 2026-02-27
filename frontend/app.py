"""
frontend/app.py
---------------
Gradio interface for the Loan Approval Prediction System.
Sends input data to a local FastAPI backend (http://localhost:8000/predict)
and displays the Approval Probability alongside visual model artefacts.

Usage
-----
    python frontend/app.py
"""

import os
import requests
import gradio as gr

# ── Configuration ────────────────────────────────────────────────────────────
BACKEND_URL = "http://localhost:8000/predict"
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TREE_IMG    = os.path.join(BASE_DIR, "model", "tree.png")
FI_IMG      = os.path.join(BASE_DIR, "model", "feature_importance.png")

# ── API Interaction ──────────────────────────────────────────────────────────
def predict_loan_approval(
    age: int,
    income: float,
    credit_score: int,
    loan_amount: float,
    loan_term: int,
    employment_status: str,
    education: str,
    marital_status: str
) -> str:
    """Sends user inputs to FastAPI and formats the response."""
    payload = {
        "age": int(age),
        "income": float(income),
        "credit_score": int(credit_score),
        "loan_amount": float(loan_amount),
        "loan_term": int(loan_term),
        "employment_status": employment_status,
        "education": education,
        "marital_status": marital_status
    }
    
    try:
        response = requests.post(BACKEND_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        
        prob = data.get("approval_probability", 0.0)
        percentage = prob * 100
        
        # Add visual flair based on probability
        if percentage >= 65:
            return f"🟢 **{percentage:.1f}%** - Highly likely to be approved"
        elif percentage >= 40:
            return f"🟡 **{percentage:.1f}%** - Borderline / Review required"
        else:
            return f"🔴 **{percentage:.1f}%** - Low chance of approval"
            
    except requests.exceptions.ConnectionError:
        return "⚠️ **Error:** Cannot connect to the backend API. Is `backend/main.py` running on localhost:8000?"
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code
        detail = e.response.json().get("detail", str(e))
        return f"⚠️ **Error {status}:** {detail}"
    except Exception as e:
        return f"⚠️ **Unexpected Error:** {str(e)}"

# ── Gradio UI ────────────────────────────────────────────────────────────────
# Use a modern, clean theme
theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont('Inter'), 'ui-sans-serif', 'system-ui', 'sans-serif']
)

custom_css = """
/* Improve the main container layout */
.gradio-container {
    max-width: 1200px !important;
    margin: auto;
}

/* Beautiful output box with glassmorphism */
.output-box {
    background: linear-gradient(135deg, rgba(120, 120, 120, 0.1), rgba(120, 120, 120, 0.05));
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-radius: 16px;
    border: 1px solid rgba(128, 128, 128, 0.2);
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    padding: 30px !important;
    font-size: 1.3rem !important;
    text-align: center;
    min-height: 100px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 10px;
}

/* Make the title stand out */
.main-title {
    text-align: center;
    background: -webkit-linear-gradient(45deg, #4F46E5, #06B6D4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3rem !important;
    font-weight: 800 !important;
    margin-bottom: 0.5rem !important;
}

.sub-title {
    text-align: center;
    color: var(--body-text-color-subdued);
    font-size: 1.2rem !important;
    margin-bottom: 2rem !important;
}

/* Make group panels look like sleek cards */
.gradio-group {
    border-radius: 12px !important;
    border: 1px solid var(--border-color-primary) !important;
    background: var(--background-fill-secondary) !important;
    padding: 20px !important;
    margin-bottom: 15px !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.gradio-group:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 15px rgba(0, 0, 0, 0.1) !important;
}

/* Big magical predict button */
.predict-btn {
    background: linear-gradient(90deg, #4F46E5 0%, #06B6D4 100%) !important;
    border: none !important;
    color: white !important;
    font-weight: bold !important;
    font-size: 1.2rem !important;
    border-radius: 12px !important;
    padding: 15px !important;
    transition: all 0.3s ease !important;
    margin-top: 15px !important;
}

.predict-btn:hover {
    transform: scale(1.02) !important;
    box-shadow: 0 10px 25px rgba(79, 70, 229, 0.4) !important;
}
"""

with gr.Blocks(title="Loan Predictor") as demo:
    
    # Header
    gr.Markdown("<h1 class='main-title'>🏦 Loan Approval Prediction System</h1>")
    gr.Markdown("<p class='sub-title'>Decision Tree ML Model — Real-time probability of loan approval</p>")
    
    with gr.Row():
        # Left column: Input form
        with gr.Column(scale=5, variant="panel"):
            gr.Markdown("### 📋 Applicant Details")
            
            # Group items logically for better flow with the new CSS
            with gr.Group(elem_classes="gradio-group"):
                with gr.Row():
                    age = gr.Slider(minimum=18, maximum=80, value=35, step=1, label="Age")
                    marital_status = gr.Dropdown(
                        choices=["single", "married"], 
                        value="single", 
                        label="Marital Status"
                    )
            
            with gr.Group(elem_classes="gradio-group"):
                with gr.Row():
                    employment_status = gr.Dropdown(
                        choices=["employed", "self-employed", "unemployed"], 
                        value="employed", 
                        label="Employment Status"
                    )
                    education = gr.Dropdown(
                        choices=["graduate", "not graduate"], 
                        value="graduate", 
                        label="Education"
                    )
            
            with gr.Group(elem_classes="gradio-group"):
                with gr.Row():
                    income = gr.Number(value=60000, label="Annual Income ($)", minimum=0)
                    credit_score = gr.Slider(minimum=300, maximum=850, value=650, step=1, label="Credit Score")
            
            with gr.Group(elem_classes="gradio-group"):
                with gr.Row():
                    loan_amount = gr.Number(value=150000, label="Requested Loan Amount ($)", minimum=0)
                    loan_term = gr.Slider(minimum=12, maximum=360, value=60, step=12, label="Loan Term (Months)")
            
            predict_btn = gr.Button("✨ Predict Approval Probability", elem_classes="predict-btn", size="lg")
            
        # Right column: Results and Visualisations
        with gr.Column(scale=7):
            gr.Markdown("### 🎯 Prediction")
            result_output = gr.Markdown(
                "Waiting for input... Fill out the details and click predict.",
                elem_classes="output-box"
            )
            
            gr.HTML("<br>")
            
            gr.Markdown("### 🧠 Model Insights")
            
            with gr.Tabs():
                with gr.Tab("📊 Feature Importance"):
                    gr.Markdown("Shows which factors have the highest impact on the model's decisions.")
                    fi_path = FI_IMG if os.path.exists(FI_IMG) else None
                    gr.Image(value=fi_path, label="Gini Importance")
                
                with gr.Tab("🌲 Decision Tree"):
                    gr.Markdown("The actual logic paths the model uses (zoom in to read conditions).")
                    tree_path = TREE_IMG if os.path.exists(TREE_IMG) else None
                    gr.Image(value=tree_path, label="Model Logic")

    # Wire up the button
    predict_btn.click(
        fn=predict_loan_approval,
        inputs=[
            age, income, credit_score, loan_amount, loan_term,
            employment_status, education, marital_status
        ],
        outputs=result_output,
        api_name=False
    )

# ── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Launch on port 7860 (default)
    print("=" * 45)
    print(" Frontend: http://127.0.0.1:7860")
    print(" Backend (API): http://127.0.0.1:8000")
    print("=" * 45)
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=theme, css=custom_css)
