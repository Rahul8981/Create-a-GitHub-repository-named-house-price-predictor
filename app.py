import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pkl"

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]


@st.cache_resource
def load_or_train_model():
    """Load model.pkl, or train the same Random Forest used in the notebook."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH), "Loaded the saved model.pkl file."

    # The notebook uses this exact dataset, split, and Random Forest setup.
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    X = df[FEATURES]
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    return model, "Trained a new model and saved it as model.pkl."


st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California House Price Predictor")
st.write(
    "Estimate the median house value for a California neighborhood "
    "using the eight features from the California Housing dataset."
)
st.caption(
    "Educational machine-learning demonstration. Predictions are estimates, "
    "not property valuations or financial advice."
)

with st.spinner("Loading the model (first launch may take a few minutes)..."):
    try:
        model, model_status = load_or_train_model()
    except Exception as exc:
        st.error(
            "The model could not be loaded or trained. Check your internet "
            "connection (the California Housing dataset may need to download) "
            "and the deployment logs."
        )
        st.exception(exc)
        st.stop()

st.success(model_status)

st.subheader("Enter neighborhood information")
left, right = st.columns(2)

with left:
    med_inc = st.slider(
        "Median income (in $10,000 units)", 0.5, 15.0, 4.0, 0.1,
        help="The dataset's MedInc feature."
    )
    house_age = st.slider("Median house age (years)", 1, 52, 25)
    ave_rooms = st.slider("Average rooms per household", 0.8, 15.0, 5.0, 0.1)
    ave_bedrms = st.slider(
        "Average bedrooms per household", 0.3, 5.0, 1.0, 0.05
    )

with right:
    population = st.number_input(
        "Block population", min_value=3, max_value=35682, value=1000, step=1
    )
    ave_occup = st.slider(
        "Average household occupancy", 0.7, 10.0, 3.0, 0.1
    )
    latitude = st.number_input(
        "Latitude", min_value=32.54, max_value=41.95, value=34.05, step=0.01
    )
    longitude = st.number_input(
        "Longitude", min_value=-124.35, max_value=-114.31,
        value=-118.24, step=0.01
    )

if st.button("Predict house value", type="primary", use_container_width=True):
    input_row = pd.DataFrame(
        [[med_inc, house_age, ave_rooms, ave_bedrms, population,
          ave_occup, latitude, longitude]],
        columns=FEATURES
    )
    predicted_value = float(model.predict(input_row)[0])
    predicted_dollars = predicted_value * 100_000

    st.divider()
    st.subheader("Estimated median house value")
    st.metric("Prediction", f"${predicted_dollars:,.0f}")
    st.caption(
        "The model target is measured in units of $100,000. "
        "The displayed value converts the prediction into US dollars."
    )

with st.expander("About this project and model"):
    st.markdown(
        """
        - **Dataset:** California Housing dataset from scikit-learn
        - **Rows:** 20,640
        - **Features:** 8
        - **Final model:** Random Forest Regressor
        - **Random Forest settings:** 100 estimators, random_state=42
        - **Notebook test results:** MAE 0.3275; R² 0.8051
        """
    )
    st.info(
        "The notebook's reported metrics are from its 80/20 test split. "
        "Actual predictions depend on the input values and should be treated "
        "as approximate."
    )
