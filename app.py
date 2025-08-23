import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import sys
import os
import shap

# Add the project's root directory to the Python path to allow for package-like imports.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))
from backend.core.predictor import ModelPredictor

@st.cache_resource
def get_predictor():
    """Loads and caches the main ModelPredictor class."""
    return ModelPredictor()

@st.cache_data
def load_data(path: str = "data/project_data.csv") -> pd.DataFrame:
    """Loads and caches the historical project data from a CSV file."""
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        st.error(f"Error: The data file was not found at '{path}'.")
        return pd.DataFrame()

def render_estimator_tab(predictor: ModelPredictor, df_original: pd.DataFrame):
    """Renders the main UI for the 'Cost Estimator' tab."""
    with st.container(border=True):
        with st.form(key="estimation_form"):
            st.header("Project Specifications")
            col1, col2, col3 = st.columns(3)
            with col1:
                project_type = st.selectbox("Project Type", options=df_original["project_type"].unique())
                team_size = st.slider("Team Size", 1, 10, 5)
            with col2:
                client_industry = st.selectbox("Client Industry", options=df_original["client_industry"].unique())
                duration_weeks = st.slider("Duration (Weeks)", 10, 52, 18)
            with col3:
                complexity_score = st.slider("Complexity Score (1-10)", 1.0, 10.0, 5.0, 0.5)

            st.subheader("Features")
            feature_cols = st.columns(4)
            features = {
                "has_user_auth": feature_cols[0].checkbox("User Auth", True),
                "has_payments": feature_cols[1].checkbox("Payments"),
                "has_ml_features": feature_cols[2].checkbox("ML Features"),
                "has_mobile_app": feature_cols[3].checkbox("Mobile App"),
                "has_custom_design": feature_cols[0].checkbox("Custom Design", True),
                "has_realtime_features": feature_cols[1].checkbox("Real-time"),
                "has_third_party_integrations": feature_cols[2].checkbox("Integrations", True),
                "has_advanced_security": feature_cols[3].checkbox("Security"),
            }
            
            submitted = st.form_submit_button("✨ Generate Estimate", use_container_width=True, type="primary")
            saved = st.form_submit_button("💾 Save for Comparison", use_container_width=True)

    if submitted or saved:
        if df_original.empty:
            st.error("Cannot process estimate because the source data could not be loaded.")
            return

        input_data = pd.DataFrame([{
            "project_type": project_type, "client_industry": client_industry,
            "team_size": team_size, "duration_weeks": duration_weeks,
            "complexity_score": complexity_score, **{k: int(v) for k, v in features.items()}
        }])
        result = predictor.predict_with_explanation(input_data)
        
        if submitted:
            with st.container(border=True):
                st.header("✅ Estimation Results")
                res_cols = st.columns(3)
                res_cols[0].metric("Most Likely Cost (Estimate)", f"${result['prediction']:,.2f}")
                res_cols[1].metric("Estimated Range (90% Confidence)", f"${result['lower_bound']:,.2f} - ${result['upper_bound']:,.2f}")
                res_cols[2].metric("Estimate Confidence", result['confidence_level'], help=result['confidence_message'])
                
                st.divider()
                st.subheader("💡 Cost Drivers (Why?)")
                st.write("This chart shows what influenced the cost. Red features increased the estimate, blue features decreased it.")
                plt.figure(figsize=(10, 8))
                shap.plots.waterfall(result['shap_values'], max_display=14, show=False)
                st.pyplot(plt.gcf(), bbox_inches="tight")
                plt.clf()

        if saved:
            summary = f"{project_type} ({complexity_score:.1f}) | {team_size} people, {duration_weeks} wks"
            st.session_state.comparison_list.append({
                "Scenario": summary,
                "Estimated Cost": f"${result['prediction']:,.2f}",
                "Estimated Range": f"${result['lower_bound']:,.2f} - ${result['upper_bound']:,.2f}",
                "Confidence": result['confidence_level'],
            })
            st.success(f"Scenario '{summary}' saved for comparison!")

    if st.session_state.comparison_list:
        st.divider()
        st.header("📋 Project Scenarios Comparison")
        st.dataframe(pd.DataFrame(st.session_state.comparison_list), use_container_width=True)
        if st.button("🧹 Clear Comparison List"):
            st.session_state.comparison_list = []
            st.rerun()

def render_insights_tab(predictor: ModelPredictor, df_original: pd.DataFrame):
    """Renders the UI for the 'Data Insights & Batch Prediction' tab."""
    st.header("Batch Prediction via CSV Upload")
    uploaded_file = st.file_uploader("Upload a CSV file with project data", type="csv")
    if uploaded_file:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write("Uploaded Data:", batch_df.head())
            
            predictions = []
            progress = st.progress(0, text="Processing batch predictions...")
            for i, row in batch_df.iterrows():
                expected_cols = df_original.drop(columns=['project_id', 'final_cost']).columns
                row_df = pd.DataFrame([row]).reindex(columns=expected_cols)
                result = predictor.predict_with_explanation(row_df)
                predictions.append({
                    "project_id": row.get("project_id", i + 1),
                    "estimated_cost": f"${result['prediction']:,.2f}",
                    "estimated_range": f"${result['lower_bound']:,.2f} - ${result['upper_bound']:,.2f}",
                    "confidence": result["confidence_level"],
                })
                progress.progress((i + 1) / len(batch_df), text=f"Processing project {i + 1}/{len(batch_df)}")
            
            st.success("Batch prediction complete!")
            st.write("Batch Predictions:")
            st.dataframe(pd.DataFrame(predictions))
        except Exception as e:
            st.error(f"An error occurred while processing the CSV file: {e}")
        
    st.divider()
    st.header("Exploratory Data Analysis")

    if df_original.empty:
        st.warning("Cannot display data insights because the data file was not found.")
        return

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("Distribution of Costs")
            fig, ax = plt.subplots()
            sns.histplot(df_original["final_cost"], kde=True, ax=ax, bins=30)
            ax.set_xlabel("Final Cost ($)")
            st.pyplot(fig)
        
        with st.container(border=True):
            st.subheader("Correlation of Numerical Factors")
            fig, ax = plt.subplots()
            num_df = df_original.select_dtypes(include=np.number)
            corr = num_df[["complexity_score", "team_size", "duration_weeks", "final_cost"]].corr()
            sns.heatmap(corr, annot=True, cmap="viridis", fmt=".2f")
            st.pyplot(fig)

    with col2:
        with st.container(border=True):
            st.subheader("Cost vs. Project Type (Interactive)")
            fig = px.box(
                df_original, x="final_cost", y="project_type", orientation="h",
                labels={"final_cost": "Final Cost ($)", "project_type": ""}, height=800
            )
            fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

def main():
    """Main function to run the Streamlit application."""
    st.set_page_config(page_title="Intelligent Cost Estimator", page_icon="🔮", layout="wide")
    
    # Load data and models
    predictor = get_predictor()
    df_original = load_data()

    # Initialize session state for comparison feature
    if "comparison_list" not in st.session_state:
        st.session_state.comparison_list = []

    st.title("🔮 Intelligent Cost Estimator & BI Dashboard")
    
    # Render UI tabs
    tab1, tab2 = st.tabs(["💰 Cost Estimator", "📊 Data Insights & Batch Prediction"])
    with tab1:
        if df_original.empty:
            st.error("Estimator cannot be loaded because the source data file is missing.")
        else:
            render_estimator_tab(predictor, df_original)

    with tab2:
        render_insights_tab(predictor, df_original)

if __name__ == "__main__":
    main()