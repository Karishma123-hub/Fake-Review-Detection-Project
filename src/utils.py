# src/utils.py

import pickle
import os

def save_model(model, filepath: str):
    """Saves a trained model to a file using pickle."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model successfully saved to: {filepath}")

def load_model(filepath: str):
    """Loads a trained model from a file using pickle."""
    if not os.path.exists(filepath):
        # We raise a FileNotFoundError here, which is better handled by the calling function (predict.py)
        raise FileNotFoundError(f"Error: Model file not found at {filepath}")

    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print(f"Model successfully loaded from: {filepath}")
    return model