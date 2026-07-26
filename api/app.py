import os
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# Resolve paths relative to this script's location, so the app works
# regardless of which directory `uvicorn` is launched from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "best_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "..", "models", "scaler.pkl")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


class SensorInput(BaseModel):
    AT: float
    AP: float
    RH: float
    V: float


# NOTE: this must stay identical to add_features() in src/preprocess.py —
# if you change the feature engineering there, update it here too.
def add_features(df):
    df = df.copy()
    df["AT_x_RH"] = df["AT"] * df["RH"]
    df["AT_x_AP"] = df["AT"] * df["AP"]
    df["AT_squared"] = df["AT"] ** 2
    df["AT_div_V"] = df["AT"] / (df["V"] + 1e-6)
    return df


# Serve a simple frontend only if a static/index.html file actually exists,
# so the API doesn't crash on startup when no frontend has been built yet.
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))
else:
    @app.get("/")
    def root():
        return JSONResponse({"message": "API is running. POST to /predict with JSON sensor readings."})


@app.post("/predict")
def predict(data: SensorInput):
    input_df = pd.DataFrame([data.model_dump()])

    # Reorder columns to match the order used during training (AT, V, AP, RH)
    input_df = input_df[["AT", "V", "AP", "RH"]]

    input_df = add_features(input_df)

    # Use the scaler only if the saved model actually needs scaled input
    # (Linear Regression was trained on scaled features; tree-based models
    # like Random Forest / Gradient Boosting were trained on raw features).
    if isinstance(model, LinearRegression):
        model_input = scaler.transform(input_df)
    else:
        model_input = input_df

    prediction = model.predict(model_input)[0]

    return {"predicted_power_output_mw": round(float(prediction), 2)}
