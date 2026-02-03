# app/predict.py

import os
import sys
import numpy as np

# --- FIX: Setup pathing (must be done BEFORE any 'from src...' imports) ---
current_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(current_dir, '..')
sys.path.append(PROJECT_ROOT)
# --------------------------------------------------------------------------

from src.utils import load_model

MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

def load_prediction_assets(model_name='random_forest'):
    """Loads the trained model and the feature vectorizer."""
    try:
        model = load_model(os.path.join(MODEL_DIR, f'{model_name}.pkl'))
        vectorizer = load_model(os.path.join(MODEL_DIR, 'vectorizer.pkl'))
        return model, vectorizer
    except FileNotFoundError as e:
        print(f"Error loading prediction assets: {e}")
        return None, None

def predict_review_credibility(review_text: str, model, vectorizer):
    """Predicts if a single review is fake or not."""
    if not model or not vectorizer:
        return "Prediction assets not loaded. Cannot predict."

    # 1. Vectorize the input text
    X_new = vectorizer.transform([review_text])

    # 2. Make the prediction
    prediction = model.predict(X_new)[0]
    
    # 3. Map the prediction to a human-readable label
    # Assuming 1=Fake, 0=Credible based on your training logic
    label = "Fake Review" if prediction == 1 else "Genuine Review"
    
    return label

if __name__ == '__main__':
    print("\n--- Review Credibility Predictor Initialized ---")
    
    # Load default model and vectorizer
    model, vectorizer = load_prediction_assets('random_forest')

    if model and vectorizer:
        # --- NEW INTERACTIVE INPUT LOOP ---
        while True:
            # 1. Get interactive input from the user
            review_input = input("\nEnter the review text to analyze (or type 'quit' to exit): \n> ")
            
            if review_input.lower() in ('quit', 'exit'):
                print("Exiting predictor.")
                break
            
            if not review_input.strip():
                print("Input cannot be empty. Please try again.")
                continue

            # 2. Predict and display output
            result = predict_review_credibility(review_input, model, vectorizer)
            print(f"\n[ANALYSIS RESULT]")
            print(f"Prediction: **{result}**")
            print("-------------------------")
        # --- END INTERACTIVE INPUT LOOP ---