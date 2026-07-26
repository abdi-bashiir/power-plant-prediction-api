import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


def load_data(path):
    df = pd.read_csv(path)
    return df


def check_missing_values(df):
    """Report missing values per column and drop rows with any nulls."""
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print("Missing values per column:")
    print(missing[missing > 0] if total_missing > 0 else "None found.")
    if total_missing > 0:
        df = df.dropna().reset_index(drop=True)
    return df


def add_features(df):
    df = df.copy()
    df["AT_x_RH"] = df["AT"] * df["RH"]
    df["AT_x_AP"] = df["AT"] * df["AP"]
    df["AT_squared"] = df["AT"] ** 2
    df["AT_div_V"] = df["AT"] / (df["V"] + 1e-6)
    return df


def split_and_scale(df, target_col="PE", scaler_path="models/scaler.pkl"):
    # 1. Handle missing values first
    df = check_missing_values(df)

    # 2. Feature engineering (was previously defined but never called)
    df = add_features(df)

    # 3. Split features/target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Scale (fit on train only, to avoid leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, feature_names
