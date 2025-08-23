# backend/core/predictor.py
import joblib
import pandas as pd
import os
import shap
from sklearn.ensemble import IsolationForest

def clean_feature_name(feature_name):
    """Converts a pipeline feature name into a human-readable format."""
    if feature_name.startswith('cat__'):
        parts = feature_name.replace('cat__', '').split('_', 1)
        clean_name = parts[0].replace('_', ' ').title()
        value = parts[1]
        return f"{clean_name}: {value}"
    elif feature_name.startswith('num__'):
        return feature_name.replace('num__', '').replace('_', ' ').title()
    elif feature_name.startswith('remainder__'):
        return feature_name.replace('remainder__', '').replace('_', ' ').title()
    return feature_name

class ModelPredictor:
    """
    A full-featured predictor for the Streamlit UI.

    It loads all models including the cost prediction models, confidence model,
    and the heavy SHAP explainer required for generating explanations.
    """
    def __init__(self):
        """
        Initializes the ModelPredictor by loading all required model artifacts.
        
        Raises:
            RuntimeError: If any of the required model files are not found.
        """
        script_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(script_dir, '..', 'models')
        
        try:
            self.lower_model = joblib.load(os.path.join(models_dir, "lower_bound_model.joblib"))
            self.median_model = joblib.load(os.path.join(models_dir, "median_model.joblib"))
            self.upper_model = joblib.load(os.path.join(models_dir, "upper_bound_model.joblib"))
            self.explainer = joblib.load(os.path.join(models_dir, "shap_explainer.joblib"))
            
            confidence_components = joblib.load(os.path.join(models_dir, "confidence_model.joblib"))
            self.confidence_preprocessor = confidence_components['preprocessor']
            self.iso_forest = confidence_components['iso_forest']
            
        except FileNotFoundError as e:
            raise RuntimeError(f"Could not load all necessary UI models: {e}. Please run the training script.")

    def predict_with_explanation(self, input_data: pd.DataFrame) -> dict:
        """
        Generates a prediction, confidence interval, and SHAP explanation with clean names.

        Args:
            input_data: A Pandas DataFrame with a single row of project features.

        Returns:
            A dictionary containing the prediction, bounds, confidence, and SHAP values.
        """
        # --- Cost Predictions ---
        lower_bound = self.lower_model.predict(input_data)[0]
        main_prediction = self.median_model.predict(input_data)[0]
        upper_bound = self.upper_model.predict(input_data)[0]

        # --- SHAP Explanations ---
        input_transformed_shap = self.median_model.named_steps['preprocessor'].transform(input_data)
        shap_values = self.explainer(input_transformed_shap)
        
        ugly_feature_names = self.median_model.named_steps['preprocessor'].get_feature_names_out()
        clean_feature_names = [clean_feature_name(name) for name in ugly_feature_names]
        shap_values.feature_names = clean_feature_names
        
        # --- Confidence Score Calculation ---
        input_transformed_confidence = self.confidence_preprocessor.transform(input_data)
        anomaly_score = self.iso_forest.score_samples(input_transformed_confidence)[0]
        
        if anomaly_score > -0.4583:
            confidence_level = "High"
            confidence_message = "Project specifications are similar to common past projects."
        elif anomaly_score > -0.4755:
            confidence_level = "Medium"
            confidence_message = "Some project specifications are uncommon. The estimate is a reasonable guide."
        else:
            confidence_level = "Low"
            confidence_message = "This is a highly unusual project. The cost estimate may be less accurate."

        return {
            "prediction": main_prediction,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "shap_values": shap_values[0],
            "confidence_level": confidence_level,
            "confidence_message": confidence_message
        }