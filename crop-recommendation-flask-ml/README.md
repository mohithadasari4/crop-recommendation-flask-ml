# Crop Recommendation System

A Flask web application that recommends a suitable crop from soil nutrients and weather values using a machine learning model.

## Features

- Enter Nitrogen, Phosphorus, Potassium, temperature, humidity, soil pH, and rainfall in a simple web form.
- Input validation with clear error messages.
- Shows the recommended crop and the top 3 predictions with model confidence.
- Trains and compares three models (Random Forest, Decision Tree, KNN) and uses the one with the best test accuracy.

## Tech Stack

Python, Flask, scikit-learn, pandas, joblib, HTML, CSS

## How It Works

1. `train_model.py` reads `data/Crop_recommendation.csv`, splits it into train and test sets, trains three models, compares their test accuracy, and saves the best model to `models/crop_model.joblib` along with `models/metrics.json`.
2. `app.py` loads the saved model, validates the form input, predicts the crop, and displays the result.

## Project Structure

```
crop-recommendation-flask-ml/
├── app.py              # Flask application
├── train_model.py      # Model training and comparison
├── requirements.txt
├── .gitignore
├── data/               # Place Crop_recommendation.csv here (see data/README.md)
├── models/             # Saved model and metrics (created by train_model.py)
├── templates/          # base.html, index.html
├── static/style.css
└── tests/test_app.py
```

## Installation

```bash
git clone https://github.com/<your-username>/crop-recommendation-flask-ml.git
cd crop-recommendation-flask-ml

python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

pip install -r requirements.txt
```

## Dataset

Download the Crop Recommendation Dataset (`Crop_recommendation.csv`) from Kaggle and place it at `data/Crop_recommendation.csv`. Details are in `data/README.md`. The dataset is not included in this repository.

## Train the Model

```bash
python train_model.py
```

This prints the test accuracy of each model and saves the best one.

## Run the App

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Limitations

- Recommendations are only as good as the training dataset, which covers a fixed set of crops and typical value ranges.
- This is a learning project, not a replacement for advice from agricultural experts.
- The app takes soil nutrient values and pH as inputs; it does not detect soil type from images or location.

## Author

Dasari Mohitha, B.Tech Computer Science and Engineering
LinkedIn: https://www.linkedin.com/in/mohithadasari
