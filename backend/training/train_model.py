import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    IsolationForest,
)
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
import joblib
import os
import yaml
import optuna
import mlflow
import importlib
import shap
from typing import Dict, Any, List, Tuple

def load_config_and_data(config_path: str) -> Tuple[Dict[str, Any], pd.DataFrame, pd.Series]:
    """Loads YAML config and splits data into features (X) and target (y)."""
    print("Loading configuration and data...")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = os.path.join(project_root, config["data_path"])
    df = pd.read_csv(data_path)

    X = df.drop(columns=["project_id", "final_cost"])
    y = df["final_cost"]
    return config, X, y

def create_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Creates a preprocessor to handle numerical and categorical features."""
    print("Creating data preprocessor...")
    categorical_features = X.select_dtypes(include=["object"]).columns
    numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="passthrough",
    )
    return preprocessor

def get_model_class(class_path: str) -> Any:
    """Dynamically imports a class from a string path."""
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

def run_model_tournament(config: Dict[str, Any], preprocessor: ColumnTransformer, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> List[Dict[str, Any]]:
    """Tunes and evaluates multiple models using Optuna and MLflow."""
    print("\nStarting model tournament with Optuna...")
    model_results = []
    for model_config in config["models_to_compare"]:
        model_name = model_config["name"]
        model_class = get_model_class(model_config["class"])
        print(f"\nTuning Model: {model_name}")

        with mlflow.start_run(run_name=f"Tune_{model_name}", nested=True):
            def objective(trial):
                params = {}
                for param, values in model_config["params_tuning"].items():
                    if isinstance(list(values.values())[0], int):
                        params[param] = trial.suggest_int(param, **values)
                    else:
                        params[param] = trial.suggest_float(param, **values)
                
                regressor = model_class(**params, **config["common_params"])
                pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])
                pipeline.fit(X_train, y_train)
                preds = pipeline.predict(X_test)
                mae = mean_absolute_error(y_test, preds)
                return mae

            study = optuna.create_study(direction="minimize")
            study.optimize(objective, n_trials=config["optuna"]["n_trials"])
            
            model_results.append({
                "name": model_name,
                "mae": study.best_value,
                "params": study.best_params,
                "class": model_class
            })
            
            print(f"Best MAE for {model_name}: ${study.best_value:,.2f}")
            mlflow.log_metric("best_mae", study.best_value)
            mlflow.log_params(study.best_params)
    
    return model_results

def train_and_save_final_models(best_model_info: Dict[str, Any], preprocessor: ColumnTransformer, config: Dict[str, Any], X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """Trains and saves the final lower, median, and upper bound models."""
    print("\nTraining and saving final prediction models...")
    winner_name = best_model_info['name']
    winner_class = best_model_info['class']
    winner_params = best_model_info['params']
    final_params = {**config["common_params"], **winner_params}

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_dir = os.path.join(project_root, config["model_dir"])
    os.makedirs(model_dir, exist_ok=True)
    
    models_to_save = {}
    # Check if the winning model supports quantile loss for ranged predictions
    if "loss" in winner_class().get_params():
        models_to_save = {
            "lower_bound_model": winner_class(loss="quantile", alpha=0.05, **final_params),
            "median_model": winner_class(loss="quantile", alpha=0.5, **final_params),
            "upper_bound_model": winner_class(loss="quantile", alpha=0.95, **final_params),
        }
    else:
        # Fallback for models that don't support quantile loss (e.g., standard RandomForest)
        print(f"Warning: {winner_name} does not support quantile loss. Ranged estimates will be less accurate.")
        models_to_save = {"median_model": winner_class(**final_params)}

    for name, regressor in models_to_save.items():
        print(f"Training final model: {name}")
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])
        pipeline.fit(X_train, y_train)
        model_path = os.path.join(model_dir, f"{name}.joblib")
        joblib.dump(pipeline, model_path)
        mlflow.sklearn.log_model(pipeline, name)
    
    # Create and save a SHAP explainer for the median model
    if "median_model" in models_to_save:
        print("Creating and saving SHAP explainer...")
        median_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", models_to_save["median_model"])])
        median_pipeline.fit(X_train, y_train)
        X_train_transformed = median_pipeline.named_steps["preprocessor"].transform(X_train)
        explainer = shap.TreeExplainer(median_pipeline.named_steps["regressor"], X_train_transformed)
        explainer_path = os.path.join(model_dir, "shap_explainer.joblib")
        joblib.dump(explainer, explainer_path)
        mlflow.log_artifact(explainer_path, artifact_path="shap")

def train_and_save_confidence_model(preprocessor: ColumnTransformer, config: Dict[str, Any], X_train: pd.DataFrame) -> None:
    """Trains and saves the Isolation Forest confidence model."""
    print("Training and saving confidence model...")
    X_train_transformed = preprocessor.fit_transform(X_train)

    iso_forest = IsolationForest(contamination="auto", random_state=42)
    iso_forest.fit(X_train_transformed)

    confidence_model_components = {
        "preprocessor": preprocessor,
        "iso_forest": iso_forest
    }
    
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_dir = os.path.join(project_root, config["model_dir"])
    confidence_model_path = os.path.join(model_dir, "confidence_model.joblib")
    joblib.dump(confidence_model_components, confidence_model_path)
    mlflow.log_artifact(confidence_model_path, artifact_path="confidence_model")

def main():
    """Main execution block for the model training pipeline."""
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    config, X, y = load_config_and_data(config_path)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    preprocessor = create_preprocessor(X)

    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name=config["mlflow"]["run_name"]) as parent_run:
        
        model_results = run_model_tournament(config, preprocessor, X_train, y_train, X_test, y_test)
        
        best_model_info = min(model_results, key=lambda x: x["mae"])
        print(f"\n🏆 TOURNAMENT WINNER: {best_model_info['name']} with MAE: ${best_model_info['mae']:,.2f}")
        mlflow.log_param("winning_model", best_model_info['name'])
        
        train_and_save_final_models(best_model_info, preprocessor, config, X_train, y_train)
        train_and_save_confidence_model(preprocessor, config, X_train)
        
        print("\n" + "="*50)
        print("FINAL RESULTS SUMMARY")
        print("="*50)
        for result in sorted(model_results, key=lambda x: x["mae"]):
            print(f"Model: {result['name']:<20} | Best MAE: ${result['mae']:,.2f}")
        print("="*50)

    print(f"\n✅ Training pipeline complete. Run 'mlflow ui' to see results.")

if __name__ == "__main__":
    main()