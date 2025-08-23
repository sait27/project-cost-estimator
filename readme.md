# Intelligent Project Cost Estimator

This project is a full-stack data science application designed to solve a common business problem: the inaccurate estimation of project costs. It provides a pre-sales team with a tool to generate accurate, data-driven cost estimates for new software projects, complete with confidence scores and explanations.

## Problem Statement

The pre-sales team's project cost estimates are often inaccurate (sometimes up to 50% off), leading to lost bids or unprofitable projects. The team needs a system that leverages historical data to produce more reliable and justifiable cost estimates.

## Solution

This application is a comprehensive solution that includes:
- A sophisticated machine learning backend that predicts project costs.
- An intuitive web interface built with Streamlit for non-technical users.
- A REST API for programmatic access to the estimation model.

### Key Features

*   **📈 Data-Driven Insights:** An interactive dashboard that visualizes historical project data, showing cost distributions and correlations.
*   **🤖 Intelligent Single Prediction:** A simple form to input project specifications and receive an instant cost estimate.
*   **💡 Explainable AI (XAI):** Each prediction is accompanied by a SHAP waterfall plot, clearly explaining *why* the cost is what it is by showing the impact of each feature.
*   **📊 Batch Predictions:** Users can upload a CSV of multiple projects to get estimates for all of them at once.
*   **🤔 Confidence Scoring:** Each estimate includes a confidence level (High, Medium, Low) that warns the user if they are estimating a project type that is unusual compared to historical data.
*   **📋 Scenario Comparison:** A tool to save multiple "what-if" scenarios and compare their estimated costs side-by-side.
*   **⚙️ REST API:** A production-ready API endpoint for integrating the cost estimator into other systems (e.g., a CRM).

## Tech Stack

*   **Backend:** Python, FastAPI, Pandas, NumPy
*   **Machine Learning:** Scikit-learn, XGBoost, SHAP, Optuna (for hyperparameter tuning), MLflow (for experiment tracking)
*   **Frontend / UI:** Streamlit
*   **Data Visualization:** Matplotlib, Seaborn, Plotly

## Setup and Installation

To run this project locally, please follow these steps.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/sait27/project-cost-estimator.git
    cd project-cost-estimator
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install the required dependencies:**
    The `requirements.txt` file contains all necessary libraries.
    ```bash
    pip install -r requirements.txt
    ```

## How to Run the Application

The project consists of three main runnable components: the model training script, the web application, and the API.

1.  **Train the Model (run this first):**
    This script runs a model tournament, performs hyperparameter tuning with Optuna, and saves the best models and explainers to the `backend/models` directory.
    ```bash
    python backend/training/train_model.py
    ```
    *Optional: To view experiment tracking results, run `mlflow ui` in a separate terminal.*

2.  **Run the Streamlit Web Application:**
    This starts the user-facing web dashboard.
    ```bash
    streamlit run app.py
    ```
    Navigate to `http://localhost:8501` in your browser.

3.  **Run the FastAPI Server:**
    This starts the REST API.
    ```bash
    uvicorn backend.api.main:app --reload
    ```
    Navigate to `http://127.0.0.1:8000/docs` in your browser to see the interactive API documentation.

### API Usage Example

You can get a cost estimate by sending a `POST` request to the `/api/v1/estimate` endpoint.

**Example using `curl`:**
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/api/v1/estimate' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
    "project_type": "Mobile App",
    "client_industry": "Retail",
    "team_size": 6,
    "duration_weeks": 22,
    "complexity_score": 5.5,
    "has_user_auth": 1,
    "has_payments": 1,
    "has_ml_features": 0,
    "has_mobile_app": 1,
    "has_third_party_integrations": 1,
    "has_custom_design": 1,
    "has_realtime_features": 0,
    "has_advanced_security": 0
}'
```

## Future Work

This project serves as a strong foundation. Future improvements could include:
*   **Automated Retraining:** Set up a scheduled job (e.g., a cron job or GitHub Action) to automatically retrain the model when new project data becomes available.
*   **CI/CD Pipeline:** Implement a continuous integration/continuous deployment pipeline to automate testing and deployment.
*   **Unit & Integration Tests:** Add a robust suite of tests using `pytest` to ensure the reliability and maintainability of the codebase.