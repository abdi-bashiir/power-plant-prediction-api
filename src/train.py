import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib
import os

from preprocess import load_data, split_and_scale
# Note: add_features is no longer imported/called here directly —
# split_and_scale (fixed version) already handles missing values +
# feature engineering internally, in the right order, once.


def train_and_evaluate(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled):
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        if name == "Linear Regression":
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        trained_models[name] = model

    return results, trained_models


def print_comparison_table(results):
    """Prints a clean comparison table, one row per algorithm."""
    table = pd.DataFrame(results).T  # rows = algorithms, cols = MAE/RMSE/R2
    table = table.round(4)
    print("\n=== Model Comparison Table ===")
    print(table.to_string())
    return table


def select_best_model(results, trained_models, r2_tie_threshold=0.005):
    """
    Selects the best model by highest R2.
    If the top two models are within `r2_tie_threshold` of each other on R2,
    breaks the tie using the lower RMSE (matches project-proposal.md rule).
    """
    ranked = sorted(results.items(), key=lambda kv: kv[1]["R2"], reverse=True)
    best_name, best_metrics = ranked[0]

    if len(ranked) > 1:
        second_name, second_metrics = ranked[1]
        if abs(best_metrics["R2"] - second_metrics["R2"]) < r2_tie_threshold:
            # Near-tie on R2 -> prefer whichever has lower RMSE
            if second_metrics["RMSE"] < best_metrics["RMSE"]:
                best_name, best_metrics = second_name, second_metrics

    return best_name, trained_models[best_name], best_metrics


def save_best_model(best_name, best_model, best_metrics, save_path="models/best_model.pkl"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(best_model, save_path)
    print(f"\nBest model: {best_name} "
          f"(R2={best_metrics['R2']:.4f}, RMSE={best_metrics['RMSE']:.3f}) "
          f"— saved to {save_path}")


def run_sanity_checks(best_name, best_model, X_test, X_test_scaled, y_test, feature_names, n_checks=3):
    """
    Prints n_checks sample inputs alongside the actual and predicted PE values,
    using the correct (scaled or raw) input depending on which model won.
    """
    print(f"\n=== Sanity Checks ({best_name}) ===")
    sample_idx = X_test.index[:n_checks]  # first n_checks rows of the test set

    for i, idx in enumerate(sample_idx, start=1):
        if best_name == "Linear Regression":
            # X_test_scaled is a numpy array, so we align it by position, not by label
            pos = X_test.index.get_loc(idx)
            input_row = X_test_scaled[pos].reshape(1, -1)
            display_features = X_test.loc[idx]
        else:
            input_row = X_test.loc[[idx]]
            display_features = X_test.loc[idx]

        prediction = best_model.predict(input_row)[0]
        actual = y_test.loc[idx]

        print(f"\nSample {i}:")
        print(display_features.to_dict())
        print(f"Predicted PE: {prediction:.2f} MW | Actual PE: {actual:.2f} MW")


if __name__ == "__main__":
    # Resolve paths relative to this script's location, so it works
    # regardless of which directory you run it from.
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(BASE_DIR, "..", "dataset", "ccpp_data.csv")
    scaler_path = os.path.join(BASE_DIR, "..", "models", "scaler.pkl")
    model_path = os.path.join(BASE_DIR, "..", "models", "best_model.pkl")

    df = load_data(dataset_path)

    # split_and_scale now handles missing-value checks + feature engineering
    # internally, in that order, before splitting and scaling.
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, feature_names = \
        split_and_scale(df, scaler_path=scaler_path)

    results, trained_models = train_and_evaluate(
        X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled
    )

    print_comparison_table(results)

    best_name, best_model, best_metrics = select_best_model(results, trained_models)
    save_best_model(best_name, best_model, best_metrics, save_path=model_path)

    run_sanity_checks(best_name, best_model, X_test, X_test_scaled, y_test, feature_names)
