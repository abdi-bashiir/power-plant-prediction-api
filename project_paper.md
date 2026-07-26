# Power Plant Energy Output Prediction API — Project Paper

**Author:** Abdidahir Bashir Ali

---

## 1. Problem Statement and Motivation

Electricity is one of the subjects I am most interested in learning more about, and this project was chosen as an opportunity to apply machine learning to a real problem in that space. Combined cycle power plants must constantly balance the electricity they generate with the demand placed on the grid, but their output is not constant — it changes continuously with ambient conditions such as temperature, pressure, and humidity. Without a prediction tool like the one built in this project, plant operators would have to rely on guesswork or manual calculations to estimate how much power the plant will produce under current conditions. This creates a real risk of over-generation, which wastes electricity and money, or under-generation, which can destabilize the grid and require costly emergency responses. This problem matters especially because ambient conditions change constantly throughout the day and across seasons, making manual estimation unreliable and a data-driven forecasting tool genuinely useful for operational planning.

---

## 2. Dataset and Preprocessing

This project uses the Combined Cycle Power Plant (CCPP) dataset from the UCI Machine Learning Repository, containing 9,568 rows collected from a real power plant over six years of operation. The dataset was chosen because it directly matches the project's regression problem — it provides continuous ambient sensor readings paired with the actual measured electrical output of the plant, making it well suited to building and validating a power output prediction model.

The target column is `PE` (net hourly electrical energy output, in megawatts). The four raw input features are `AT` (Ambient Temperature, °C), `AP` (Ambient Pressure, millibar), `RH` (Relative Humidity, %), and `V` (Exhaust Vacuum, cm Hg) — each of which has a direct physical relationship to the thermodynamic efficiency of a combined cycle plant's gas and steam turbines.

During preprocessing, the data was first checked for missing values (none were found). Four additional engineered features were then created — `AT_x_RH`, `AT_x_AP`, `AT_squared`, and `AT_div_V` — to help the models capture interaction and non-linear effects between ambient conditions that a purely linear combination of the raw features would miss. The data was split into an 80/20 train/test set using a fixed random seed, so that all three algorithms were compared on exactly the same split. Finally, the input features were standardized using `StandardScaler`, fitted only on the training set and then applied to both the training and test sets, in order to avoid data leakage.

---

## 3. Algorithms

Three regression algorithms were trained and compared on the same train/test split:

**Linear Regression** was included as a simple, interpretable baseline. It models the target as a weighted linear combination of the input features, which makes it fast to train and easy to reason about, and it serves as a reference point for measuring how much predictive power comes from non-linear relationships in the data.

**Random Forest Regressor** is an ensemble method that builds many decision trees on different random subsets of the data and features, then averages their predictions. It was included because it can capture non-linear interactions between ambient variables — such as temperature and humidity jointly affecting output — without requiring feature scaling, and it tends to be robust to noise in tabular data.

**Gradient Boosting Regressor**, researched independently, builds trees sequentially, with each new tree correcting the errors of the ones before it. It was included as a more advanced ensemble approach that typically performs well on smooth, non-linear tabular regression problems similar to this one.

Two of the three algorithms (Linear Regression and Random Forest) come from the bootcamp curriculum, while Gradient Boosting was researched independently through scikit-learn's documentation.

---

## 4. Results and Discussion

All three models were evaluated on the same held-out test set using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² Score.

| Algorithm | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 3.385 | 4.255 | 0.9376 |
| Random Forest | **2.350** | **3.261** | **0.9633** |
| Gradient Boosting | 2.929 | 3.802 | 0.9502 |

The best model was selected using the highest R² Score, with the lower RMSE used as a tie-breaker whenever two models were within 0.005 of each other on R². **Random Forest Regressor** achieved the best result on every metric (R² = 0.9633, RMSE = 3.261 MW), with a margin over the second-best model (Gradient Boosting) well above the tie-break threshold, so no tie-break was needed.

Random Forest's clear advantage over the purely linear baseline suggests that the relationship between ambient conditions and power output is meaningfully non-linear — consistent with the physical intuition that turbine efficiency does not respond to temperature, pressure, humidity, and vacuum in a simple additive way. Three sanity checks were run on the saved model using held-out sample inputs: predicted values differed from the actual measured output by roughly 1–5 MW, against a real output range of 420–496 MW — an error of under 1%, indicating that the deployed model generalizes well to data it was not trained on.

---

## 5. Deployment Notes

The best model (Random Forest Regressor) and its associated feature scaler were saved and deployed as a REST API built with **FastAPI**, exposing a single `POST /predict` endpoint. The endpoint accepts a JSON payload with the four raw sensor readings (`AT`, `AP`, `RH`, `V`), reconstructs the same engineered features used during training, and returns the predicted power output in megawatts as JSON:

```json
// Request
{"AT": 23.5, "AP": 1012.3, "RH": 65.0, "V": 45.8}

// Response
{"predicted_power_output_mw": 452.95}
```

In addition to the core JSON API, a small web-based frontend was built (`static/index.html`) styled as an industrial control-panel dashboard, where a user can adjust the four ambient readings using sliders and see the predicted output displayed on an animated analog-style gauge. The frontend communicates with the `/predict` endpoint directly from the browser using JavaScript's `fetch()` API.

The API was tested locally using `curl`, PowerShell's `Invoke-RestMethod`, and directly through the browser frontend, all of which returned correct predictions consistent with the model's evaluation results.

---

## 6. Lessons Learned

The most difficult part of the project was not the modeling itself but the environment and deployment setup around it. After the initial model was trained, I noticed a small issue in how it had been built and decided to rebuild the environment from scratch with a corrected version — which introduced its own complications, since some tools and dependencies had to be reinstalled and reconfigured. Later, when deploying the API, I ran into a port conflict: an older `uvicorn` process from a previous session was still holding port 8000 in the background without my knowledge, so the API kept responding with stale results even after I had fixed the code. I resolved this by identifying and terminating the leftover process, and afterward by running the server on a different port entirely to avoid the conflict.

Working through these issues taught me a lot about how APIs actually function in practice — how a client sends a request and a server processes it and returns a response — as well as why feature scaling has to be applied *after* the train/test split, fitting only on the training data, so that information from the test set never leaks into training. Understanding data leakage in this concrete way was one of the more valuable takeaways from the project.

If I were to build this project again, I would spend more time earlier on designing a more polished, professional-looking frontend, rather than treating it as an afterthought once the API was already working.

For future improvements, I would like to extend the model with additional input features that could affect prediction accuracy depending on the type of power plant, such as Fuel Flow Rate, Fuel Quality / Calorific Value, and Operating Hours (Age) — since older machines tend to run less efficiently than newer ones, and none of these factors are captured by the current ambient-only feature set.
