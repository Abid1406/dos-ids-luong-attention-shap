import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="DoS Intrusion Detection System", layout="wide")
st.markdown(
    """
    <style>
    /* Gradient background */
    .stApp {
        background: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #0f172a 100%);
        color: #f1f5f9;
    }
    /* Styled metric cards */
    [data-testid="stMetric"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        padding: 15px 20px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


class LuongAttentionDoSIDS(nn.Module):
    def __init__(self, num_features, num_classes, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(num_features, hidden_dim)
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        h = self.proj(x)
        weights = torch.softmax(self.attn(h), dim=-1)
        context = h * weights
        return self.classifier(self.dropout(context))


@st.cache_resource
def load_artifacts():
    with open("artifacts/meta.json", "r") as f:
        meta = json.load(f)
    scaler = joblib.load("artifacts/minmax_scaler.joblib")
    checkpoint = torch.load("artifacts/dos_ids_luong_sfoa.pt", map_location="cpu")

    model = LuongAttentionDoSIDS(
        num_features=checkpoint["num_features"],
        num_classes=len(meta["classes"]),
        hidden_dim=checkpoint["params"]["hidden_dim"],
        dropout=checkpoint["params"]["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, scaler, meta


model, scaler, meta = load_artifacts()
FEATURE_COLS = meta["feature_columns"]
CLASS_NAMES = meta["classes"]

st.title("DoS Intrusion Detection System")
st.write(
    f"Upload a CSV file containing the **{len(FEATURE_COLS)}** network flow features "
    "to classify traffic as **Benign** or **DoS**."
)

tab1, tab2 = st.tabs(["Live Detection", "Model Explainability & Metrics"])

with tab1:
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        missing = [c for c in FEATURE_COLS if c not in df.columns]

        if missing:
            st.error(f"Missing required columns (first 5): {missing[:5]}")
        else:
            X = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            X_scaled = scaler.transform(X).astype(np.float32)

            with torch.no_grad():
                probs = torch.softmax(model(torch.tensor(X_scaled)), dim=1)
                conf, preds = probs.max(dim=1)

            results = pd.DataFrame({
                "Row": np.arange(1, len(df) + 1),
                "Prediction": [CLASS_NAMES[p.item()] for p in preds],
                "Confidence (%)": np.round(conf.numpy() * 100, 2),
            })

            attack_count = (results["Prediction"].str.lower() != "benign").sum()
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Flows", len(results))
            col2.metric("Benign", len(results) - attack_count)
            col3.metric("Attacks Detected", int(attack_count))
            def highlight_attacks(row):
                if row["Prediction"] != "Benign":
                    return ["background-color: rgba(239, 68, 68, 0.25); color: #fca5a5;"] * len(row)
                return ["background-color: rgba(16, 185, 129, 0.15); color: #6ee7b7;"] * len(row)

            styled_df = results.head(100).style.apply(highlight_attacks, axis=1).format({"Confidence (%)": "{:.2f}"})
            st.dataframe(styled_df, use_container_width=True)

            
    
            csv_out = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Predictions CSV",
                data=csv_out,
                file_name="dos_ids_predictions.csv",
                mime="text/csv",
            )

with tab2:
    st.subheader("Confusion Matrix")
    st.image("artifacts/confusion_matrix.png", use_container_width=True)

    st.subheader("SHAP Global Feature Importance")
    col1, col2 = st.columns(2)
    with col1:
        st.image("artifacts/shap_summary.png", caption="Top 15 Features (Bar)", use_container_width=True)
    with col2:
        st.image("artifacts/shap_beeswarm.png", caption="Feature Impact (Beeswarm)", use_container_width=True)
