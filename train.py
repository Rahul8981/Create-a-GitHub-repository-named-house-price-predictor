"""Train the notebook's Random Forest model and save it as model.pkl."""
from pathlib import Path

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

def main():
    print("Loading California Housing dataset...")
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    X = df[FEATURES]
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    linear = LinearRegression()
    linear.fit(X_train, y_train)
    linear_pred = linear.predict(X_test)
    print(
        f"Linear Regression | MAE: {mean_absolute_error(y_test, linear_pred):.4f} "
        f"| R2: {r2_score(y_test, linear_pred):.4f}"
    )

    model = RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(
        f"Random Forest      | MAE: {mean_absolute_error(y_test, pred):.4f} "
        f"| R2: {r2_score(y_test, pred):.4f}"
    )

    output_path = Path(__file__).resolve().parent / "model.pkl"
    joblib.dump(model, output_path)
    print(f"\nSaved trained model to: {output_path}")

if __name__ == "__main__":
    main()
