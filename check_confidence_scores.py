import joblib
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# Define constants for file paths
MODELS_DIR = "backend/models"
DATA_PATH = "data/project_data.csv"

def analyze_confidence_scores():
    """
    Loads the trained confidence model and historical data to analyze the distribution
    of anomaly scores. This helps in setting appropriate thresholds for defining
    confidence levels (High, Medium, Low).
    """
    print("Loading confidence model and historical data...")
    
    # Load the confidence model components
    try:
        confidence_model_path = os.path.join(MODELS_DIR, "confidence_model.joblib")
        confidence_components = joblib.load(confidence_model_path)
        preprocessor = confidence_components["preprocessor"]
        iso_forest = confidence_components["iso_forest"]
    except FileNotFoundError:
        print(f"Error: {confidence_model_path} not found. Please run the training script first.")
        return

    # Load and prepare the historical feature data
    try:
        df = pd.read_csv(DATA_PATH)
        X = df.drop(columns=["project_id", "final_cost"])
    except FileNotFoundError:
        print(f"Error: Data file not found at {DATA_PATH}.")
        return

    print("Calculating anomaly scores...")
    X_transformed = preprocessor.transform(X)
    scores = iso_forest.score_samples(X_transformed)

    # --- Print key statistics to help determine thresholds ---
    print("\n--- Anomaly Score Statistics ---")
    print(f"Minimum score:   {np.min(scores):.4f}")
    print(f"Maximum score:   {np.max(scores):.4f}")
    print(f"Average score:   {np.mean(scores):.4f}")
    print(f"Median score:    {np.median(scores):.4f}")
    # The percentiles are the most useful values for setting thresholds.
    print(f"25th percentile: {np.percentile(scores, 25):.4f} (suggested High/Medium threshold)")
    print(f"10th percentile: {np.percentile(scores, 10):.4f} (suggested Medium/Low threshold)")

    # --- Visualize the score distribution ---
    plt.figure(figsize=(12, 7))
    plt.hist(scores, bins=50, edgecolor="k", alpha=0.7)
    plt.title("Distribution of Isolation Forest Anomaly Scores on Historical Data", fontsize=16)
    plt.xlabel("Anomaly Score (Higher indicates more 'normal')", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.axvline(np.percentile(scores, 25), color='green', linestyle='--', label=f'25th Percentile ({np.percentile(scores, 25):.4f})')
    plt.axvline(np.percentile(scores, 10), color='red', linestyle='--', label=f'10th Percentile ({np.percentile(scores, 10):.4f})')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    print("\nDisplaying score distribution plot. Close the plot window to exit.")
    plt.show()

if __name__ == "__main__":
    analyze_confidence_scores()