import sys, os
sys.path.append(os.path.abspath("./src"))

import data_preprocessing
import eda_visualization
import pandas as pd
import joblib

def predict(file_path):
    # Apply preprocessing
    df = data_preprocessing.load_and_preprocess(file_path)

    # Load trained model
    model = joblib.load("models/youtube_revenue_predictor.pkl")

    # Select features
    features = ['Views', 'Subscribers', 'Likes', 'Shares', 'New Comments', 'Engagement Rate']
    X = df[features]

    # Predict
    predictions = model.predict(X)
    print("Predicted Estimated Revenue (USD):", predictions[:5])  # Show first 5 predictions
    return predictions
