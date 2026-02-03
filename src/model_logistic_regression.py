# src/model_logistic_regression.py

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

def train_logistic_regression(X: tuple, y: tuple):
    """Trains a Logistic Regression model and evaluates it."""
    X_train, X_test = X
    y_train, y_test = y
    
    print("Training Logistic Regression model...")
    
    model = LogisticRegression(random_state=42, solver='liblinear', C=1.0)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    print("--- Logistic Regression Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Credible', 'Fake']))

    return model