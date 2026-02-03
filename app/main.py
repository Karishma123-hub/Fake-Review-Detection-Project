# app/main.py

import sys
import os
import pandas as pd

# --- FIX: Ensure project root is on path for all src imports ---
current_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(current_dir, '..')
sys.path.append(PROJECT_ROOT)
# -------------------------------------------------------------

from src.preprocess import preprocess_data
from src.features import extract_features
from src.model_logistic_regression import train_logistic_regression
from src.model_random_forest import train_random_forest
from src.utils import save_model

DATA_FILE_PATH = os.path.join(PROJECT_ROOT, 'data', 'fake_reviews_dataset.csv')

if __name__ == '__main__':
    print("--- Starting Review Credibility Project Pipeline ---")

    # 1. Load Data
    try:
        # CRITICAL FIX: Using sep='\t' (Tab Separator)
        data = pd.read_csv(DATA_FILE_PATH, sep='\t')
        print(f"Data loaded successfully. Shape: {data.shape}")
        
        # --- NEW CODE: PRINT ACTUAL COLUMN NAMES (To fix KeyError) ---
        print(f"Actual Columns Found: {data.columns.tolist()}") 
        # -----------------------------------------------------------
        
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATA_FILE_PATH}")
        sys.exit(1)
    except pd.errors.ParserError as e:
        print(f"Data Parsing Error: {e}")
        print("Hint: The CSV separator might be wrong. Try sep=',' or check the raw file.")
        sys.exit(1)

    # 2. Preprocess Data (The KeyError will happen here)
    data_clean = preprocess_data(data)

    # 3. Feature Extraction
    # Note: 'review_text_clean' is the column created in preprocess.py
    X, y, vectorizer = extract_features(data_clean, text_column='review_text_clean', target_column='is_fake')

    # 4. Model Training and Evaluation
    
    # Train Logistic Regression
    print("\nStarting training logistic regression...")
    log_reg_model = train_logistic_regression(X, y)
    save_model(log_reg_model, os.path.join(PROJECT_ROOT, 'models', 'logistic_regression.pkl'))
    
    # Train Random Forest
    print("\nStarting training random forest...")
    rf_model = train_random_forest(X, y)
    save_model(rf_model, os.path.join(PROJECT_ROOT, 'models', 'random_forest.pkl'))
    
    # Save the vectorizer for prediction
    save_model(vectorizer, os.path.join(PROJECT_ROOT, 'models', 'vectorizer.pkl'))

    print("\n--- Pipeline Finished. Models saved. ---")