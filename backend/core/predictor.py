# backend/core/api_predictor.py
import joblib
import pandas as pd
import os
from sklearn.ensemble import IsolationForest # We still need this for confidence

class ApiPredictor:
    def __init__(self):
        """
        Loads only the models needed for the API:
        - Quantile regression models for cost prediction.
        - Confidence model for reliability scoring.
        - DOES NOT load the SHAP explainer to avoid heavy dependencies.
        """
        script_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(script_dir, '..', 'models')
        
        try:
            self.lower_model = joblib.load(os.path.join(models_dir, "lower_bound_model.joblib"))
            self.median_model = joblib.load(os.path.join(models_dir, "median_model.joblib"))
            self.upper_model = joblib.load(os.path.join(models_dir, "upper_bound_model.joblib"))
            
            confidence_components = joblib.load(os.path.join(models_dir, "confidence_model.joblib"))
            self.confidence_preprocessor = confidence_components['preprocessor']
            self.iso_forest = confidence_components['iso_forest']
            
        except FileNotFoundError as e:
            raise RuntimeError(f"Could not load all necessary API models: {e}. Please run the training script first.")

    def predict(self, input_data: pd.DataFrame):
        """
        Generates a prediction, confidence interval, and confidence score.
        """
        # --- Cost Predictions ---
        lower_bound = self.lower_model.predict(input_data)[0]
        main_prediction = self.median_model.predict(input_data)[0]
        upper_bound = self.upper_model.predict(input_data)[0]
        
        # --- Confidence Score Calculation ---
        input_transformed_confidence = self.confidence_preprocessor.transform(input_data)
        anomaly_score = self.iso_forest.score_samples(input_transformed_confidence)[0]
        
        # Using the data-driven thresholds we found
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
            "confidence_level": confidence_level,
            "confidence_message": confidence_message
        }