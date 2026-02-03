# REVIEW CREDIBILITY PROJECT

This project implements a machine learning pipeline to classify product reviews as either **credible** or **fake**.

## Project Structure

* `app/`: Contains the main execution logic and prediction entry points.
    * `main.py`: Runs the full pipeline (data loading, preprocessing, feature engineering, and model training).
    * `predict.py`: Loads a trained model and makes predictions on new data.
* `data/`: Stores the raw dataset.
    * `fake_reviews_dataset.csv`: The dataset used for training and evaluation.
* `src/`: Contains core reusable functions for the ML pipeline.
    * `preprocess.py`: Functions for cleaning and preparing raw data.
    * `features.py`: Functions for extracting numerical features (e.g., TF-IDF).
    * `model_*.py`: Individual scripts for training and evaluating specific ML models (Logistic Regression, Random Forest).
    * `utils.py`: Utility functions for common tasks like saving/loading models.
* `requirements.txt`: Lists all necessary Python dependencies.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [repository_url]
    cd REVIEW_CREDIBILITY_PROJECT
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Place Data:**
    Ensure your `fake_reviews_dataset.csv` is placed in the `data/` directory.

## Usage

### 1. Training the Models

Run the main script to execute the full data pipeline and train the models:

```bash
python app/main.py