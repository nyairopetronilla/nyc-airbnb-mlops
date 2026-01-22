from metaflow import FlowSpec, step, Parameter, card, current
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _to_jsonable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(x) for x in obj]
    return obj


def _make_drift_report_html(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_features: list,
    categorical_features: list,
    out_path: Path,
    alpha: float = 0.01,
    top_k_categories: int = 20,
):
    """
    Drift detection (stable, no Evidently):
      - Numeric: KS test p-value < alpha => drifted
      - Categorical: Chi-square on top K categories p-value < alpha => drifted

    Writes a simple self-contained HTML report and returns a dict summary.
    """
    from scipy.stats import ks_2samp, chi2_contingency

    drifted = []
    details = {}

    # Numeric drift: KS test
    for c in numeric_features:
        if c not in reference_df.columns or c not in current_df.columns:
            continue
        a = reference_df[c].dropna().astype(float).values
        b = current_df[c].dropna().astype(float).values
        if len(a) < 100 or len(b) < 100:
            continue

        p = float(ks_2samp(a, b).pvalue)
        drift = p < alpha
        if drift:
            drifted.append(c)
        details[c] = {"type": "numeric", "test": "KS", "p_value": p, "drifted": drift}

    # Categorical drift: Chi-square
    for c in categorical_features:
        if c not in reference_df.columns or c not in current_df.columns:
            continue

        ref_counts = reference_df[c].fillna("NA").astype(str).value_counts().head(top_k_categories)
        cur_counts = current_df[c].fillna("NA").astype(str).value_counts().head(top_k_categories)
        cats = sorted(set(ref_counts.index).union(set(cur_counts.index)))
        if len(cats) < 2:
            continue

        table = np.array(
            [
                [int(ref_counts.get(cat, 0)) for cat in cats],
                [int(cur_counts.get(cat, 0)) for cat in cats],
            ]
        )
        try:
            p = float(chi2_contingency(table)[1])
        except Exception:
            continue

        drift = p < alpha
        if drift:
            drifted.append(c)
        details[c] = {"type": "categorical", "test": "Chi-square", "p_value": p, "drifted": drift}

    drifted = sorted(list(set(drifted)))
    total = len(numeric_features) + len(categorical_features)
    drift_fraction = (len(drifted) / total) if total else 0.0

    # Basic HTML report
    rows = []
    for col, info in sorted(details.items(), key=lambda x: (x[1]["drifted"], x[0]), reverse=True):
        rows.append(
            f"<tr>"
            f"<td>{col}</td>"
            f"<td>{info['type']}</td>"
            f"<td>{info['test']}</td>"
            f"<td>{info['p_value']:.4g}</td>"
            f"<td>{'YES' if info['drifted'] else 'NO'}</td>"
            f"</tr>"
        )

    html = f"""
    <html>
      <head>
        <meta charset="utf-8"/>
        <title>NYC Airbnb Drift Report</title>
        <style>
          body {{ font-family: Arial, sans-serif; margin: 24px; }}
          .kpi {{ display: flex; gap: 16px; margin-bottom: 16px; }}
          .card {{ border: 1px solid #ddd; padding: 12px 16px; border-radius: 8px; }}
          table {{ border-collapse: collapse; width: 100%; }}
          th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
          th {{ background: #f5f5f5; }}
        </style>
      </head>
      <body>
        <h1>Data Drift Report (Stage 8)</h1>
        <p><b>Method:</b> KS test (numeric), Chi-square (categorical) with alpha={alpha}</p>

        <div class="kpi">
          <div class="card"><b>Total features</b><br/>{total}</div>
          <div class="card"><b>Drifted features</b><br/>{len(drifted)}</div>
          <div class="card"><b>Drift fraction</b><br/>{drift_fraction:.3f}</div>
        </div>

        <h2>Drifted Features</h2>
        <p>{", ".join(drifted) if drifted else "None detected."}</p>

        <h2>Per-Feature Tests</h2>
        <table>
          <tr>
            <th>Feature</th><th>Type</th><th>Test</th><th>p-value</th><th>Drifted</th>
          </tr>
          {''.join(rows)}
        </table>
      </body>
    </html>
    """.strip()

    out_path.write_text(html, encoding="utf-8")

    summary = {
        "method": "fallback_stats",
        "alpha": alpha,
        "drifted_features": drifted,
        "total_features": total,
        "drift_fraction": float(drift_fraction),
        "report_path": str(out_path),
    }
    return summary


class NYCAirbnbFlow(FlowSpec):
    """
    NYC Airbnb Open Data - End-to-End MLOps demo (9 stages)

    start -> ingest -> clean -> split -> eda -> train -> evaluate
          -> package_model -> prepare_serving_bundle
          -> drift_report -> retrain_trigger -> end
    """

    data_path = Parameter(
        "data_path",
        default="data/raw/AB_NYC_2019.csv",
        help="Path to the NYC Airbnb CSV file",
    )
    random_seed = Parameter("random_seed", default=42, help="Random seed")

    drift_fraction_threshold = Parameter(
        "drift_fraction_threshold",
        default=0.3,
        help="Retrain if (drifted_features / total_features) >= threshold",
    )

    simulate_drift = Parameter(
        "simulate_drift",
        default=False,
        help="Simulate drift by shifting numeric features in 'current' split.",
    )

    @step
    def start(self):
        # Stage 1
        self.problem_statement = "Predict NYC Airbnb nightly price."
        self.target = "price"
        self.target_transform = "log1p(price)"
        self.primary_metric_name = "RMSE on log1p(price)"
        self.next(self.ingest)

    @step
    def ingest(self):
        # Stage 2
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"Dataset not found at: {self.data_path}\n"
                "Put AB_NYC_2019.csv in data/raw/ or run with --data_path=/path/to/file.csv"
            )

        df = pd.read_csv(self.data_path)
        self.raw_shape = df.shape
        self.columns = list(df.columns)
        self.df = df
        self.next(self.clean)

    @step
    def clean(self):
        # Stage 2
        df = self.df.copy()

        if "price" not in df.columns:
            raise ValueError("Expected column 'price' in dataset.")

        df = df.dropna(subset=["price"])
        df = df[df["price"] > 0]

        if "reviews_per_month" in df.columns:
            df["reviews_per_month"] = df["reviews_per_month"].fillna(0)

        cap = df["price"].quantile(0.99)
        df["price"] = np.minimum(df["price"], cap)

        self.cleaned_shape = df.shape
        self.df_clean = df
        self.next(self.split)

    @step
    def split(self):
        # Stage 2
        df = self.df_clean

        rng = np.random.default_rng(int(self.random_seed))
        idx = np.arange(len(df))
        rng.shuffle(idx)

        n = len(df)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)

        train_idx = idx[:n_train]
        val_idx = idx[n_train : n_train + n_val]
        test_idx = idx[n_train + n_val :]

        self.train_df = df.iloc[train_idx].reset_index(drop=True)
        self.val_df = df.iloc[val_idx].reset_index(drop=True)
        self.test_df = df.iloc[test_idx].reset_index(drop=True)

        self.next(self.eda)

    @card
    @step
    def eda(self):
        # Stage 3
        import matplotlib.pyplot as plt

        df = self.train_df.copy()

        self.eda_summary = {
            "train_rows": int(len(df)),
            "val_rows": int(len(self.val_df)),
            "test_rows": int(len(self.test_df)),
            "price_min": float(df["price"].min()),
            "price_median": float(df["price"].median()),
            "price_mean": float(df["price"].mean()),
            "price_max": float(df["price"].max()),
            "missing_by_column": df.isna().sum().to_dict(),
        }

        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)

        fig_path = reports_dir / "price_log_hist.png"
        plt.figure()
        plt.hist(np.log1p(df["price"].astype(float)), bins=50)
        plt.title("log(1+price) distribution (train)")
        plt.xlabel("log(1+price)")
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(fig_path)

        self.eda_price_hist_path = str(fig_path)
        self.next(self.train)

    @step
    def train(self):
        # Stage 4
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.impute import SimpleImputer
        from sklearn.ensemble import HistGradientBoostingRegressor

        candidate_numeric = [
            "latitude",
            "longitude",
            "minimum_nights",
            "number_of_reviews",
            "reviews_per_month",
            "calculated_host_listings_count",
            "availability_365",
        ]
        candidate_categorical = ["neighbourhood_group", "neighbourhood", "room_type"]

        numeric_features = [c for c in candidate_numeric if c in self.train_df.columns]
        categorical_features = [c for c in candidate_categorical if c in self.train_df.columns]

        if not numeric_features and not categorical_features:
            raise ValueError("No usable features found.")

        self.feature_columns = {"numeric": numeric_features, "categorical": categorical_features}
        all_features = numeric_features + categorical_features

        X_train = self.train_df[all_features].copy()
        y_train = np.log1p(self.train_df["price"].astype(float))

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", ohe),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features),
            ],
            remainder="drop",
            sparse_threshold=0.0,
        )

        model = HistGradientBoostingRegressor(random_state=int(self.random_seed))

        self.model_pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )
        self.model_pipeline.fit(X_train, y_train)

        self.next(self.evaluate)

    @card
    @step
    def evaluate(self):
        # Stage 5
        from sklearn.metrics import mean_absolute_error, mean_squared_error

        all_features = self.feature_columns["numeric"] + self.feature_columns["categorical"]

        def eval_split(df):
            X = df[all_features].copy()
            y_true = np.log1p(df["price"].astype(float))
            y_pred = self.model_pipeline.predict(X)
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            mae = float(mean_absolute_error(y_true, y_pred))
            return {"rmse": rmse, "mae": mae}

        self.val_metrics = eval_split(self.val_df)
        self.test_metrics = eval_split(self.test_df)
        self.primary_metric = float(self.val_metrics["rmse"])

        self.next(self.package_model)

    @step
    def package_model(self):
        # Stage 6
        import joblib

        out_dir = Path("artifacts")
        out_dir.mkdir(exist_ok=True)

        model_path = out_dir / "model_pipeline.joblib"
        meta_path = out_dir / "model_metadata.json"

        joblib.dump(self.model_pipeline, model_path)

        metadata = {
            "run_id": str(current.run_id),
            "problem_statement": self.problem_statement,
            "target": self.target,
            "target_transform": self.target_transform,
            "feature_columns": self.feature_columns,
            "val_metrics": self.val_metrics,
            "test_metrics": self.test_metrics,
            "primary_metric_name": self.primary_metric_name,
            "primary_metric_value": self.primary_metric,
            "prediction_inverse_transform": "expm1(pred)",
        }
        meta_path.write_text(json.dumps(_to_jsonable(metadata), indent=2), encoding="utf-8")

        self.model_artifact_path = str(model_path)
        self.metadata_artifact_path = str(meta_path)

        self.next(self.prepare_serving_bundle)

    @step
    def prepare_serving_bundle(self):
        # Stage 7
        serving_dir = Path("serving")
        serving_dir.mkdir(exist_ok=True)

        (serving_dir / "model_pipeline.joblib").write_bytes(Path(self.model_artifact_path).read_bytes())
        (serving_dir / "model_metadata.json").write_text(
            Path(self.metadata_artifact_path).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        all_features = self.feature_columns["numeric"] + self.feature_columns["categorical"]
        sample = {}
        for f in all_features:
            if f == "latitude":
                sample[f] = 40.7
            elif f == "longitude":
                sample[f] = -73.9
            elif f in self.feature_columns["numeric"]:
                sample[f] = 1
            else:
                if f == "room_type":
                    sample[f] = "Private room"
                elif f == "neighbourhood_group":
                    sample[f] = "Brooklyn"
                elif f == "neighbourhood":
                    sample[f] = "Kensington"
                else:
                    sample[f] = "UNKNOWN"

        (serving_dir / "sample_request.json").write_text(json.dumps(sample, indent=2), encoding="utf-8")
        self.serving_dir = str(serving_dir)

        self.next(self.drift_report)

    @step
    def drift_report(self):
        # Stage 8 (no Evidently, stable)
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        report_path = reports_dir / "drift_report.html"

        reference = self.train_df.copy()
        current_df = self.test_df.copy()

        if bool(self.simulate_drift):
            for col in self.feature_columns["numeric"]:
                if col in current_df.columns:
                    current_df[col] = current_df[col].astype(float) * 1.05

        drift_summary = _make_drift_report_html(
            reference_df=reference,
            current_df=current_df,
            numeric_features=self.feature_columns["numeric"],
            categorical_features=self.feature_columns["categorical"],
            out_path=report_path,
            alpha=0.01,
        )

        self.drift_info = drift_summary
        self.drift_report_path = str(report_path)

        self.next(self.retrain_trigger)

    @step
    def retrain_trigger(self):
        # Stage 9
        drift_fraction = float(self.drift_info.get("drift_fraction", 0.0))
        threshold = float(self.drift_fraction_threshold)

        self.retrain_needed = drift_fraction >= threshold

        out = {
            "run_id": str(current.run_id),
            "retrain_needed": bool(self.retrain_needed),
            "drift_fraction": drift_fraction,
            "threshold": threshold,
            "drifted_features": self.drift_info.get("drifted_features", []),
            "report_path": self.drift_report_path,
            "method": self.drift_info.get("method"),
        }

        Path("reports").mkdir(exist_ok=True)
        Path("reports/retrain_flag.json").write_text(
            json.dumps(_to_jsonable(out), indent=2),
            encoding="utf-8",
        )

        self.retrain_flag_path = "reports/retrain_flag.json"
        self.next(self.end)

    @step
    def end(self):
        print("✅ Pipeline ran successfully")
        print("Val metrics:", self.val_metrics)
        print("Test metrics:", self.test_metrics)
        print("Serving dir:", self.serving_dir)
        print("Drift report:", self.drift_report_path)
        print("Retrain flag:", self.retrain_flag_path)
        print("Retrain needed:", self.retrain_needed)


if __name__ == "__main__":
    NYCAirbnbFlow()
