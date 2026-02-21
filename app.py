from flask import Flask, render_template, request
import numpy as np
import joblib
import xgboost as xgb

app = Flask(__name__)

# Load models safely
rf = joblib.load("random_forest.pkl")
meta_learner = joblib.load("meta_learner.pkl")
scaler = joblib.load("scaler.pkl")
rfe = joblib.load("rfe_selector.pkl")

# Load XGBoost model from JSON
xgb_model = xgb.Booster()
xgb_model.load_model("xgboost.json")

# Feature names from UCI dataset
feature_names = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
    "compactness_worst", "concavity_worst", "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect 30 features by name
        features = [float(request.form[name]) for name in feature_names]
        features = np.array(features).reshape(1, -1)

        # Preprocess: scale + select
        features_scaled = scaler.transform(features)
        features_selected = rfe.transform(features_scaled)

        # Random Forest prediction
        rf_pred = rf.predict_proba(features_selected)[:, 1]

        # XGBoost prediction
        dtest = xgb.DMatrix(features_selected)
        xgb_pred = xgb_model.predict(dtest)

        # Stack for meta-learner
        meta_features = np.column_stack((rf_pred, xgb_pred))

        # Final prediction
        pred_prob = meta_learner.predict_proba(meta_features)[0, 1]
        diagnosis = "Malignant" if pred_prob > 0.5 else "Benign"

        return render_template(
            "result.html",
            prediction=diagnosis,
            probability=round(float(pred_prob), 3)
        )
    except Exception as e:
        return f"Error processing input: {e}", 400

if __name__ == "__main__":
    app.run(debug=True)
