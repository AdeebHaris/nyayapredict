import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score

def train_and_save_models():
    print("=" * 65)
    print("  NyayaPredict: Training Multi-Quantile Duration Regressor")
    print("=" * 65)

    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "processed" / "real_indian_cases_tabular.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Processed tabular dataset not found at: {data_path}")

    print(f"[Data] Loading processed tabular dataset from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"[Data] Loaded {len(df):,} real Indian court case records.")

    categorical_features = ["court", "bench_type", "category", "petitioner_type"]
    numerical_features = [
        "statute_count", "precedent_citations_count", 
        "procedural_tier_count", "has_interim_stay", "word_count"
    ]
    target = "duration_years"

    # Filter invalid/extreme duration outliers
    df = df[(df[target] >= 0.2) & (df[target] <= 25.0)].dropna(subset=categorical_features + numerical_features + [target])
    print(f"[Data] Valid training records after quality filtering: {len(df):,} cases.")

    X = df[categorical_features + numerical_features]
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    # Use OrdinalEncoder with native categorical support in HistGradientBoostingRegressor
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_features),
            ("num", "passthrough", numerical_features)
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Train 3 Quantile Regressors:
    # 0.10 -> Optimistic (10th %ile fast-track)
    # 0.50 -> Expected (Median)
    # 0.90 -> Max Delay (90th %ile upper bound)
    quantiles = [0.10, 0.50, 0.90]
    models = {}

    for q in quantiles:
        name = "optimistic" if q == 0.10 else "median" if q == 0.50 else "max_delay"
        print(f"\n[Training] Fitting HistGradientBoostingRegressor for Quantile α={q} ({name})...")
        hgb = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=150,
            max_depth=6,
            learning_rate=0.08,
            categorical_features=[0, 1, 2, 3],
            random_state=42
        )
        hgb.fit(X_train_proc, y_train)
        models[name] = hgb

        # Evaluate Quantile Pinball Loss
        preds = hgb.predict(X_test_proc)
        pinball_loss = np.mean(np.maximum(q * (y_test - preds), (q - 1) * (y_test - preds)))
        print(f"  --> α={q} Pinball Loss: {pinball_loss:.4f} | Mean Predicted: {np.mean(preds):.2f} years")

    # Evaluate Median Model Performance
    med_preds = models["median"].predict(X_test_proc)
    mae = mean_absolute_error(y_test, med_preds)
    r2 = r2_score(y_test, med_preds)
    print(f"\n[Evaluation] Median Model (50th %ile) Performance on Real Test Cases:")
    print(f"  • Mean Absolute Error (MAE): {mae:.3f} years (~{round(mae * 12, 1)} months)")
    print(f"  • R² Coefficient: {r2:.4f}")

    # Export Trained Pipeline Package
    save_dir = Path(__file__).resolve().parent / "saved_models" / "duration"
    save_dir.mkdir(parents=True, exist_ok=True)

    package = {
        "preprocessor": preprocessor,
        "models": models,
        "feature_names": {
            "categorical": categorical_features,
            "numerical": numerical_features
        },
        "metrics": {
            "mae_years": round(float(mae), 3),
            "r2": round(float(r2), 4)
        }
    }

    model_path = save_dir / "duration_regressor.joblib"
    joblib.dump(package, model_path)
    print(f"\n[Export] Successfully exported duration regressor package to:\n  --> {model_path}!")

if __name__ == "__main__":
    train_and_save_models()
