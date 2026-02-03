# src/model_random_forest.py

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def train_random_forest(X: tuple, y: tuple):
    """Trains a Random Forest model and evaluates it."""
    X_train, X_test = X
    y_train, y_test = y
    
    print("Training Random Forest model...")
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    print("--- Random Forest Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Credible', 'Fake']))

    return model