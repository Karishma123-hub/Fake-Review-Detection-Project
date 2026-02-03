# src/preprocess.py

import pandas as pd
import re

# Define the actual column names found in your dataset
TEXT_COL = 'text_'
LABEL_COL = 'label'
RATING_COL = 'rating' # Use the correct column name from the data

def clean_text(text):
    """Basic text cleaning: lowercase, remove punctuation and numbers."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    # Remove special characters and punctuation
    text = re.sub(r'[^a-z\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Main preprocessing function for the dataset."""
    print("Starting data preprocessing...")

    # 1. Drop rows with missing values in key columns
    df.dropna(subset=[TEXT_COL, RATING_COL], inplace=True) # Ensure RATING_COL is present for 'is_fake' creation

    # --- 2. Fix the target column ('is_fake') using RATING_COL ---
    print("Defining binary target based on rating...")
    
    # Clean the rating column (in case it also has text) and convert to float
    df['rating_clean'] = df[RATING_COL].astype(str).str.replace(r'[^\d\.]', '', regex=True).astype(float)
    
    # Define IS_FAKE: Assuming ratings 1.0/2.0 are FAKE (1), and others are CREDIBLE (0)
    df['is_fake'] = df['rating_clean'].apply(lambda x: 1 if x < 3.0 else 0)
    
    # 3. Apply text cleaning to the actual text column
    df['review_text_clean'] = df[TEXT_COL].apply(clean_text)
    
    print(f"Preprocessing complete. Cleaned data shape: {df.shape}")

    # 4. Drop the unused columns
    df.drop(columns=['category', LABEL_COL, RATING_COL, TEXT_COL, 'rating_clean'], inplace=True, errors='ignore')

    # 5. Return only the required columns (FIXED)
    # The return statement should only contain the two created columns
    return df[['is_fake', 'review_text_clean']].copy()