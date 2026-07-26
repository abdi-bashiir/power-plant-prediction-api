import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import load_data, split_and_scale
# add_features is no longer imported/called here directly — split_and_scale
# (fixed version) already handles missing values + feature engineering
# internally, in the right order.


def print_metrics(y_test, y_pred, model_name="Model"):
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"{model_name}: MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.4f}")
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def run_sanity_checks(model, X_test, y_test, n_checks=3):
    print("\n--- Sanity Checks (3 sample predictions) ---")

    samples = X_test.sample(n=n_checks, random_state=1)
    predictions = model.predict(samples)

    for i, (idx, row) in enumerate(samples.iterrows()):
        actual = y_test.loc[idx]
        print(f"\nSample {i + 1}:")
        print(f"  Input  -> AT={row['AT']:.2f}, AP={row['AP']:.2f}, "
              f"RH={row['RH']:.2f}, V={row['V']:.2f}")
        print(f"  Predicted PE = {predictions[i]:.2f} MW | Actual PE = {actual:.2f} MW")


def plot_actual_vs_predicted(y_test, y_pred, model_name, output_dir):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.4)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Actual PE (MW)")
    plt.ylabel("Predicted PE (MW)")
    plt.title(f"Actual vs Predicted — {model_name}")
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{model_name.replace(' ', '_')}_actual_vs_predicted.png")
    plt.savefig(save_path)
    print(f"Saved plot: {save_path}")
    plt.close()


def plot_feature_importance(model, feature_names, output_dir):
    if not hasattr(model, "feature_importances_"):
        print(f"\n(Skipping feature importance plot — {type(model).__name__} "
              f"has no `feature_importances_` attribute; that's only available "
              f"for tree-based models like Random Forest / Gradient Boosting.)")
        return None

    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False)

    plt.figure(figsize=(8, 6))
    importances.plot(kind="barh")
    plt.title(f"Feature Importance — {type(model).__name__}")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(save_path)
    print(f"Saved plot: {save_path}")
    plt.close()

    return importances


if __name__ == "__main__":
    # Resolve paths relative to this script's location, so it works
    # regardless of which directory you run it from.
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(BASE_DIR, "..", "dataset", "ccpp_data.csv")
    scaler_path = os.path.join(BASE_DIR, "..", "models", "scaler.pkl")
    model_path = os.path.join(BASE_DIR, "..", "models", "best_model.pkl")
    plots_dir = os.path.join(BASE_DIR, "..", "notebooks")

    df = load_data(dataset_path)

    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, feature_names = \
        split_and_scale(df, scaler_path=scaler_path)

    best_model = joblib.load(model_path)
    model_name = type(best_model).__name__  # e.g. "RandomForestRegressor" — always accurate

    # Use scaled input only if the saved model is Linear Regression;
    # tree-based models were trained on raw (unscaled) features.
    if isinstance(best_model, LinearRegression):
        X_eval = X_test_scaled
    else:
        X_eval = X_test

    y_pred = best_model.predict(X_eval)

    print_metrics(y_test, y_pred, model_name=model_name)
    run_sanity_checks(best_model, X_test, y_test)
    plot_actual_vs_predicted(y_test, y_pred, model_name=model_name, output_dir=plots_dir)
    plot_feature_importance(best_model, X_train.columns, output_dir=plots_dir)
