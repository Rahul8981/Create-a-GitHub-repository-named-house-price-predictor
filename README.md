# 🏠 House Price Predictor

A Streamlit machine-learning application that estimates California neighborhood median house values using the California Housing dataset. The project demonstrates data exploration, model comparison, evaluation, model persistence, and deployment.

**Live demo:** Add your Streamlit Community Cloud URL here after deployment.

## Dataset

- **Dataset:** California Housing (provided by scikit-learn)
- **Records:** 20,640
- **Input features:** 8
- **Target:** `MedHouseVal` (median house value, in units of $100,000)
- **Missing values:** None in the notebook's dataset check

Features: median income, house age, average rooms, average bedrooms, population, average occupancy, latitude, and longitude.

## Workflow

1. Load the California Housing dataset using `fetch_california_housing(as_frame=True)`.
2. Check the dataset and missing values.
3. Split data into 80% training and 20% testing with `random_state=42`.
4. Compare Linear Regression and Random Forest Regressor.
5. Evaluate using Mean Absolute Error (MAE) and R².
6. Save the Random Forest model with Joblib.
7. Serve predictions through Streamlit.

## Models and notebook results

| Model | MAE | R² |
|---|---:|---:|
| Linear Regression | 0.5332 | 0.5758 |
| Random Forest Regressor | 0.3275 | 0.8051 |

The Random Forest model performed better on the notebook's test split: it had a lower MAE and a higher R² score. The Random Forest used 100 estimators and `random_state=42`.

**MAE units:** The target is expressed in units of $100,000, so an MAE of 0.3275 corresponds to approximately $32,754.26 in target-value units.

## Run locally

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/YOUR_USERNAME/house-price-predictor.git
cd house-price-predictor
pip install -r requirements.txt
python train.py
streamlit run app.py
```

`train.py` downloads the scikit-learn California Housing dataset, repeats the notebook's train/test split and model setup, prints the evaluation metrics, and creates `model.pkl`.

If `model.pkl` is not present when the Streamlit app starts, `app.py` will train the same Random Forest model automatically. The first launch therefore needs internet access to download the dataset and may take a few minutes.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open https://share.streamlit.io/ and connect your GitHub account.
3. Create an app and select this repository.
4. Set the branch to `main` and the main file path to `app.py`.
5. Deploy. The app can train and cache its model on first startup if `model.pkl` is not committed.

## What I learned

- How to load and inspect a real-world regression dataset and check for missing values.
- How to compare a linear baseline with an ensemble model using MAE and R².
- How to save a trained scikit-learn model and build an interactive prediction interface with Streamlit.

## Built with

Python · pandas · scikit-learn · Joblib · Streamlit · Git · GitHub

## Author

**Rahul Singh**

Add your GitHub profile link here.
