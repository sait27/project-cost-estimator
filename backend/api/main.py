import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ..core.predictor import ApiPredictor

app = FastAPI(
    title="Project Cost Estimator API",
    description="API for predicting project costs with confidence intervals.",
    version="1.0.0"
)

try:
    predictor = ApiPredictor()
except Exception as e:
    # Fail fast if the models can't be loaded, as the API is useless without them.
    raise RuntimeError(f"Could not initialize ApiPredictor: {e}")

class ProjectFeatures(BaseModel):
    """
    Defines the structure and data types for API input.
    Default values are provided to make testing in the /docs UI easier.
    """
    project_type: str = "Web App"
    client_industry: str = "Technology"
    team_size: int = 5
    duration_weeks: int = 20
    complexity_score: float = 5.0
    has_user_auth: int = 1
    has_payments: int = 0
    has_ml_features: int = 0
    has_mobile_app: int = 0
    has_third_party_integrations: int = 1
    has_custom_design: int = 1
    has_realtime_features: int = 0
    has_advanced_security: int = 0

@app.get("/")
def read_root():
    """ A simple root endpoint to confirm the API is running. """
    return {"message": "Welcome to the Cost Estimator API. Go to /docs for the interactive documentation."}

@app.get("/health")
def health_check():
    """ A simple health check endpoint to confirm the API is alive. """
    return {"status": "ok"}

@app.post("/api/v1/estimate")
def estimate_cost(features: ProjectFeatures):
    """
    Takes project features in JSON format and returns an estimated cost,
    an estimated range, and the model's confidence in that estimate.
    """
    try:
        input_df = pd.DataFrame([features.dict()])
        result = predictor.predict(input_data=input_df)

        return {
            "estimated_cost": result['prediction'],
            "estimated_range": {
                "lower_bound": result['lower_bound'],
                "upper_bound": result['upper_bound']
            },
            "confidence": {
                "level": result['confidence_level'],
                "message": result['confidence_message']
            }
        }
    except Exception as e:
        # If anything goes wrong during prediction, return a 500 server error.
        raise HTTPException(status_code=500, detail=str(e))