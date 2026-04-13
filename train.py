import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import json

# Student: Buddona Ganesh Subhash - 2022BCS0091

def main():
    print("=" * 50)
    print("Wine Quality Regression Training")
    print("Run by: Buddona Ganesh Subhash - 2022BCS0091")
    print("=" * 50)

    # Load Wine Quality dataset from UCI
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    data = pd.read_csv(url, sep=";")

    print(f"\nDataset shape: {data.shape}")
    print(f"Features: {list(data.columns[:-1])}")
    print(f"Target: {data.columns[-1]}")

    # Split features and target
    X = data.drop("quality", axis=1)
    y = data["quality"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n--- Model Evaluation ---")
    print(f"MSE: {mse:.4f}")
    print(f"R2:  {r2:.4f}")
    print(f"Run completed by: Buddona Ganesh Subhash - 2022BCS0091")

    # Save model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("\nModel saved to model.pkl")

    # Save metrics
    metrics = {"mse": round(mse, 4), "r2": round(r2, 4)}
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Metrics saved to metrics.json")

if __name__ == "__main__":
    main()
