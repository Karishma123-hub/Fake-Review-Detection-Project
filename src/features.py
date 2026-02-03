# src/features.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

def extract_features(df: pd.DataFrame, text_column: str, target_column: str, test_size=0.2, random_state=42):
    """Splits data and extracts features using TF-IDF."""
    print("Starting feature extraction (TF-IDF)...")

    X_data = df[text_column]
    y_data = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=test_size, random_state=random_state, stratify=y_data
    )

    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

    # Fit and transform
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    print(f"Features extracted. Train set shape: {X_train_vectorized.shape}")
    
    X = (X_train_vectorized, X_test_vectorized)
    y = (y_train, y_test)
    
    return X, y, vectorizer