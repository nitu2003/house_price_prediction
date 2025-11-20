# main.py

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocess import load_boston_dataset, basic_cleaning, get_features_and_target
from src.model import train_linear_regression, evaluate_model, save_model, plot_actual_vs_predicted

def main():

    print("\n📌 Loading dataset...")
    df = load_boston_dataset()

    print("\n📌 Performing basic cleaning...")
    df = basic_cleaning(df)

    print("\n📌 Splitting features and target...")
    X, y = get_features_and_target(df)

    print("\n📌 Splitting into train & test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\n📌 Training Linear Regression model...")
    model = train_linear_regression(X_train, y_train)

    print("\n📌 Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test)

    print("\n📈 Model Performance:")
    print(f"MAE  : {metrics['mae']}")
    print(f"RMSE : {metrics['rmse']}")
    print(f"R2   : {metrics['r2']}")

    print("\n📌 Saving trained model...")
    save_model(model, "house_price_lr.pkl")

    print("\n📊 Saving Actual vs Predicted plot...")
    plot_actual_vs_predicted(y_test, metrics['y_pred'], "actual_vs_predicted.png")

    print("\n✅ DONE! Check project folder for model & plot.")


if __name__ == "__main__":
    main()
