"""Pure-NumPy Deep Artificial Neural Network (ANN) for Air Quality Prediction.

Architecture (Dual-Head Multi-Layer Perceptron):
  Input (10 standardized features):
    [pm25, pm10, no2, so2, co, o3, temp_c, humidity_pct, wind_kmh, hour_sin_cos_encoded -> hour]
  Shared Trunk:
    Dense(10 -> 64) + ReLU + Dropout(0.10)
    Dense(64 -> 32) + ReLU
  Dual Heads:
    - Regression Head:     Dense(32 -> 1) predicting next-hour / current continuous AQI (0-500)
    - Classification Head: Dense(32 -> 6) + Softmax predicting CPCB AQI Category (0..5)

Optimized with Mini-Batch Adam, He initialization, L2 weight decay, and chronological
train/validation/test splitting (70% / 15% / 15%) to prevent temporal leakage.

Supports:
  1. Real CSV ingestion (--csv path/to/city_day.csv or UCI Beijing CSV)
  2. Clearly labelled offline synthetic stress-test benchmark (--benchmark-rows N)
"""
from __future__ import annotations
import argparse
import json
import os
import time
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd

from ml.aqi_calculator import CPCB_BREAKPOINTS, AQI_CATEGORIES, category_from_aqi

FEATURE_NAMES = [
    "pm25", "pm10", "no2", "so2", "co", "o3",
    "temp_c", "humidity_pct", "wind_kmh", "hour"
]

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
WEIGHTS_PATH = os.path.join(ARTIFACT_DIR, "aqi_ann_weights.npz")
METRICS_PATH = os.path.join(ARTIFACT_DIR, "aqi_ann_metrics.json")
JS_WEIGHTS_PATH = os.path.join(ARTIFACT_DIR, "aqi_ann_web_weights.json")


def vectorized_sub_index(vals: np.ndarray, pollutant: str) -> np.ndarray:
    """Vectorized CPCB linear interpolation for fast 100k+ row labelling."""
    x = np.maximum(vals.astype(np.float32), 0.0)
    out = np.full_like(x, 500.0, dtype=np.float32)
    bps = CPCB_BREAKPOINTS[pollutant]
    assigned = np.zeros(x.shape, dtype=bool)
    for c_lo, c_hi, i_lo, i_hi in bps:
        mask = (~assigned) & (x <= c_hi)
        if np.any(mask):
            out[mask] = i_lo + ((i_hi - i_lo) / (c_hi - c_lo)) * (x[mask] - c_lo)
            assigned |= mask
    return out


def vectorized_cpcb_aqi(X: np.ndarray) -> np.ndarray:
    subs = [
        vectorized_sub_index(X[:, 0], "pm25"),
        vectorized_sub_index(X[:, 1], "pm10"),
        vectorized_sub_index(X[:, 2], "no2"),
        vectorized_sub_index(X[:, 3], "so2"),
        vectorized_sub_index(X[:, 4], "co"),
        vectorized_sub_index(X[:, 5], "o3"),
    ]
    return np.maximum.reduce(subs)


def aqi_to_class_ids(aqi: np.ndarray) -> np.ndarray:
    cls = np.zeros(aqi.shape, dtype=np.int64)
    cls[(aqi > 50.0) & (aqi <= 100.0)] = 1
    cls[(aqi > 100.0) & (aqi <= 200.0)] = 2
    cls[(aqi > 200.0) & (aqi <= 300.0)] = 3
    cls[(aqi > 300.0) & (aqi <= 400.0)] = 4
    cls[aqi > 400.0] = 5
    return cls


def generate_synthetic_benchmark(n_rows: int = 100000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a clearly labelled synthetic stress-test dataset with realistic
    meteorological-pollutant coupling (e.g., low wind + high humidity inversion -> higher next-hour AQI)."""
    rng = np.random.default_rng(seed)
    # Regime mixture covering all 6 CPCB bands so every class is well represented
    regimes = rng.choice(6, size=n_rows, p=[0.18, 0.22, 0.24, 0.16, 0.12, 0.08])
    pm25_base = np.array([18.0, 46.0, 76.0, 108.0, 185.0, 320.0], dtype=np.float32)[regimes]
    pm25 = np.clip(pm25_base * rng.lognormal(0.0, 0.28, size=n_rows), 2.0, 480.0)
    pm10 = np.clip(pm25 * rng.uniform(1.25, 2.2, size=n_rows) + rng.normal(8.0, 12.0, size=n_rows), 5.0, 580.0)
    no2 = np.clip(pm25 * rng.uniform(0.35, 0.95, size=n_rows) + rng.normal(12.0, 10.0, size=n_rows), 2.0, 380.0)
    so2 = np.clip(pm25 * rng.uniform(0.15, 0.55, size=n_rows) + rng.normal(6.0, 8.0, size=n_rows), 1.0, 350.0)
    co = np.clip(0.35 + (pm25 / 85.0) * rng.uniform(0.6, 1.5, size=n_rows) + rng.normal(0.0, 0.25, size=n_rows), 0.05, 32.0)
    hour = rng.integers(0, 24, size=n_rows).astype(np.float32)
    temp_c = np.clip(24.0 + 9.0 * np.sin((hour - 9.0) * np.pi / 12.0) + rng.normal(0.0, 6.0, size=n_rows), 2.0, 46.0)
    humidity_pct = np.clip(58.0 - 0.7 * (temp_c - 24.0) + rng.normal(0.0, 14.0, size=n_rows), 12.0, 98.0)
    wind_kmh = np.clip(rng.gamma(2.2, 4.5, size=n_rows) * (1.15 - 0.09 * regimes), 0.5, 42.0)
    # Photochemical O3 peaks in sunny afternoons
    sun_factor = np.maximum(0.0, np.sin((hour - 6.0) * np.pi / 12.0))
    o3 = np.clip(22.0 + 75.0 * sun_factor * (temp_c / 32.0) + 0.18 * no2 + rng.normal(0.0, 15.0, size=n_rows), 4.0, 290.0)

    X = np.column_stack([pm25, pm10, no2, so2, co, o3, temp_c, humidity_pct, wind_kmh, hour]).astype(np.float32)

    # Target: Next-hour forecasted AQI = current CPCB AQI adjusted by dispersion physics
    # (stagnant low wind + high humidity traps pollutants; higher wind disperses them)
    current_aqi = vectorized_cpcb_aqi(X)
    dispersion_delta = (
        -0.85 * (wind_kmh - 9.0)
        + 0.14 * (humidity_pct - 55.0)
        - 0.22 * (temp_c - 24.0)
        + 4.5 * np.cos((hour - 21.0) * np.pi / 12.0)  # nocturnal boundary layer trapping
    ).astype(np.float32)
    noise = rng.normal(0.0, 4.5, size=n_rows).astype(np.float32)
    y_reg = np.clip(current_aqi + dispersion_delta + noise, 5.0, 500.0).astype(np.float32)
    y_cls = aqi_to_class_ids(y_reg)
    return X, y_reg, y_cls


def load_real_csv(csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real UCI Beijing or Kaggle India Air Quality CSV into the 10-feature schema."""
    df = pd.read_csv(csv_path)
    col_map = {c.lower().strip(): c for c in df.columns}

    def pick(candidates: List[str], default: float) -> np.ndarray:
        for cand in candidates:
            if cand in col_map:
                s = pd.to_numeric(df[col_map[cand]], errors="coerce")
                return s.fillna(s.median()).to_numpy(dtype=np.float32)
        return np.full(len(df), default, dtype=np.float32)

    pm25 = pick(["pm2.5", "pm25"], 50.0)
    pm10 = pick(["pm10"], 90.0)
    no2 = pick(["no2"], 35.0)
    so2 = pick(["so2"], 15.0)
    co = pick(["co"], 1.2)
    # UCI Beijing reports CO in ug/m3 (median > 100); convert to mg/m3 if needed
    if np.nanmedian(co) > 50.0:
        co = co / 1000.0
    o3 = pick(["o3"], 45.0)
    temp_c = pick(["temp", "temperature", "temp_c"], 25.0)
    humidity_pct = pick(["humidity", "rh", "humidity_pct"], 55.0)
    wind_kmh = pick(["wspm", "wind_speed", "wind_kmh"], 8.0)
    # UCI Beijing WSPM is in m/s; convert to km/h if median < 6
    if "wspm" in col_map:
        wind_kmh = wind_kmh * 3.6
    hour = pick(["hour"], 12.0)

    X = np.column_stack([pm25, pm10, no2, so2, co, o3, temp_c, humidity_pct, wind_kmh, hour]).astype(np.float32)
    if "aqi" in col_map:
        y_raw = pd.to_numeric(df[col_map["aqi"]], errors="coerce")
        valid = ~y_raw.isna()
        X = X[valid]
        y_reg = np.clip(y_raw[valid].to_numpy(dtype=np.float32), 0.0, 500.0)
    else:
        y_reg = vectorized_cpcb_aqi(X)
    y_cls = aqi_to_class_ids(y_reg)
    return X, y_reg, y_cls


class DualHeadAQI_ANN:
    """Vectorized NumPy Dual-Head MLP (10 -> 64 -> 32 -> [1 reg, 6 cls]) with Adam."""

    def __init__(self, in_dim: int = 10, h1: int = 64, h2: int = 32, n_classes: int = 6, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        self.n_classes = n_classes
        self.params: Dict[str, np.ndarray] = {
            "W1": (rng.standard_normal((in_dim, h1)) * np.sqrt(2.0 / in_dim)).astype(np.float32),
            "b1": np.zeros((1, h1), dtype=np.float32),
            "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
            "b2": np.zeros((1, h2), dtype=np.float32),
            "W_reg": (rng.standard_normal((h2, 1)) * np.sqrt(1.0 / h2)).astype(np.float32),
            "b_reg": np.zeros((1, 1), dtype=np.float32),
            "W_cls": (rng.standard_normal((h2, n_classes)) * np.sqrt(1.0 / h2)).astype(np.float32),
            "b_cls": np.zeros((1, n_classes), dtype=np.float32),
        }
        self.mean = np.zeros((1, in_dim), dtype=np.float32)
        self.std = np.ones((1, in_dim), dtype=np.float32)

    def fit_scaler(self, X_train: np.ndarray) -> None:
        self.mean = X_train.mean(axis=0, keepdims=True).astype(np.float32)
        self.std = np.maximum(X_train.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X.astype(np.float32) - self.mean) / self.std).astype(np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / exp_x.sum(axis=1, keepdims=True)

    def forward(self, X_norm: np.ndarray, dropout: float = 0.0, rng: Optional[np.random.Generator] = None):
        z1 = X_norm @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        if dropout > 0.0 and rng is not None:
            mask1 = (rng.random(a1.shape) >= dropout).astype(np.float32) / (1.0 - dropout)
            a1 = a1 * mask1
        else:
            mask1 = None
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.maximum(0.0, z2)
        y_reg_scaled = a2 @ self.params["W_reg"] + self.params["b_reg"]  # target scaled / 500
        logits = a2 @ self.params["W_cls"] + self.params["b_cls"]
        probs = self._softmax(logits)
        return y_reg_scaled, probs, (X_norm, z1, a1, mask1, z2, a2)

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_norm = self.transform(X)
        y_reg_scaled, probs, _ = self.forward(X_norm, dropout=0.0)
        aqi_pred = np.clip(y_reg_scaled.ravel() * 500.0, 0.0, 500.0)
        return aqi_pred, probs

    def fit(
        self,
        X_train: np.ndarray,
        y_reg_train: np.ndarray,
        y_cls_train: np.ndarray,
        X_val: np.ndarray,
        y_reg_val: np.ndarray,
        y_cls_val: np.ndarray,
        epochs: int = 15,
        batch_size: int = 512,
        lr: float = 2.5e-3,
        l2: float = 1e-4,
        dropout: float = 0.08,
        seed: int = 42,
    ) -> List[Dict[str, float]]:
        self.fit_scaler(X_train)
        Xn_tr = self.transform(X_train)
        Xn_va = self.transform(X_val)
        y_reg_tr_s = (y_reg_train / 500.0).reshape(-1, 1).astype(np.float32)

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        rng = np.random.default_rng(seed)
        n = len(Xn_tr)
        history: List[Dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = Xn_tr[idx]
                yb_reg = y_reg_tr_s[idx]
                yb_cls = y_cls_train[idx]
                bs = len(idx)

                y_hat, probs, cache = self.forward(xb, dropout=dropout, rng=rng)
                _, z1, a1, mask1, z2, a2 = cache

                # Joint loss: 10 * MSE(reg) + 0.35 * CrossEntropy(cls)
                d_yreg = (20.0 / bs) * (y_hat - yb_reg)
                d_logits = probs.copy()
                d_logits[np.arange(bs), yb_cls] -= 1.0
                d_logits *= (0.35 / bs)

                grads = {}
                grads["W_reg"] = a2.T @ d_yreg + l2 * self.params["W_reg"]
                grads["b_reg"] = d_yreg.sum(axis=0, keepdims=True)
                grads["W_cls"] = a2.T @ d_logits + l2 * self.params["W_cls"]
                grads["b_cls"] = d_logits.sum(axis=0, keepdims=True)

                d_a2 = d_yreg @ self.params["W_reg"].T + d_logits @ self.params["W_cls"].T
                d_z2 = d_a2 * (z2 > 0)
                grads["W2"] = a1.T @ d_z2 + l2 * self.params["W2"]
                grads["b2"] = d_z2.sum(axis=0, keepdims=True)

                d_a1 = d_z2 @ self.params["W2"].T
                if mask1 is not None:
                    d_a1 = d_a1 * mask1
                d_z1 = d_a1 * (z1 > 0)
                grads["W1"] = xb.T @ d_z1 + l2 * self.params["W1"]
                grads["b1"] = d_z1.sum(axis=0, keepdims=True)

                step += 1
                lr_t = lr * (0.95 ** (epoch - 1))
                for k in self.params:
                    m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] ** 2)
                    m_hat = m[k] / (1.0 - beta1 ** step)
                    v_hat = v[k] / (1.0 - beta2 ** step)
                    self.params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

            # Evaluate epoch
            tr_pred, tr_probs = self.predict(X_train[: min(10000, len(X_train))])
            va_pred, va_probs = self.predict(X_val)
            tr_mae = float(np.mean(np.abs(tr_pred - y_reg_train[: len(tr_pred)])))
            va_mae = float(np.mean(np.abs(va_pred - y_reg_val)))
            va_rmse = float(np.sqrt(np.mean((va_pred - y_reg_val) ** 2)))
            va_acc = float(np.mean(np.argmax(va_probs, axis=1) == y_cls_val))
            history.append({
                "epoch": epoch,
                "train_mae": round(tr_mae, 3),
                "val_mae": round(va_mae, 3),
                "val_rmse": round(va_rmse, 3),
                "val_cls_acc": round(va_acc, 4),
            })
        return history

    def save(self, path: str = WEIGHTS_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std, **self.params)

    def export_web_json(self, path: str = JS_WEIGHTS_PATH) -> Dict[str, Any]:
        """Export compact rounded float weights so index.html runs the real ANN in JS."""
        payload = {
            "features": FEATURE_NAMES,
            "mean": [round(float(x), 5) for x in self.mean.ravel()],
            "std": [round(float(x), 5) for x in self.std.ravel()],
            "W1": np.round(self.params["W1"], 4).tolist(),
            "b1": np.round(self.params["b1"].ravel(), 4).tolist(),
            "W2": np.round(self.params["W2"], 4).tolist(),
            "b2": np.round(self.params["b2"].ravel(), 4).tolist(),
            "W_reg": np.round(self.params["W_reg"].ravel(), 4).tolist(),
            "b_reg": round(float(self.params["b_reg"].ravel()[0]), 4),
            "W_cls": np.round(self.params["W_cls"], 4).tolist(),
            "b_cls": np.round(self.params["b_cls"].ravel(), 4).tolist(),
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
        return payload

    @classmethod
    def load(cls, path: str = WEIGHTS_PATH) -> "DualHeadAQI_ANN":
        data = np.load(path)
        W1 = data["W1"]
        W2 = data["W2"]
        W_cls = data["W_cls"]
        model = cls(in_dim=W1.shape[0], h1=W1.shape[1], h2=W2.shape[1], n_classes=W_cls.shape[1])
        model.mean = data["mean"]
        model.std = data["std"]
        for k in model.params:
            model.params[k] = data[k]
        return model


def compute_permutation_importance(model: DualHeadAQI_ANN, X_test: np.ndarray, y_test: np.ndarray, seed: int = 42) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    sample_n = min(5000, len(X_test))
    Xs = X_test[:sample_n]
    ys = y_test[:sample_n]
    base_pred, _ = model.predict(Xs)
    base_mae = float(np.mean(np.abs(base_pred - ys)))
    importances = []
    for j, name in enumerate(FEATURE_NAMES):
        Xp = Xs.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        pred_p, _ = model.predict(Xp)
        delta_mae = max(0.0, float(np.mean(np.abs(pred_p - ys))) - base_mae)
        importances.append({"feature": name, "mae_increase": round(delta_mae, 3)})
    importances.sort(key=lambda d: d["mae_increase"], reverse=True)
    return importances


def train_and_evaluate(csv_path: Optional[str] = None, benchmark_rows: int = 100000, epochs: int = 15) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if csv_path:
        X, y_reg, y_cls = load_real_csv(csv_path)
        dataset_mode = "real_csv"
        dataset_label = os.path.basename(csv_path)
    else:
        X, y_reg, y_cls = generate_synthetic_benchmark(n_rows=benchmark_rows, seed=42)
        dataset_mode = "synthetic_stress_test_benchmark"
        dataset_label = f"Offline Synthetic Stress-Test Benchmark ({benchmark_rows:,} rows, CPCB/WHO calibrated)"

    n = len(X)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    X_tr, y_reg_tr, y_cls_tr = X[:n_tr], y_reg[:n_tr], y_cls[:n_tr]
    X_va, y_reg_va, y_cls_va = X[n_tr : n_tr + n_va], y_reg[n_tr : n_tr + n_va], y_cls[n_tr : n_tr + n_va]
    X_te, y_reg_te, y_cls_te = X[n_tr + n_va :], y_reg[n_tr + n_va :], y_cls[n_tr + n_va :]

    model = DualHeadAQI_ANN(in_dim=10, h1=64, h2=32, n_classes=6, seed=42)
    history = model.fit(X_tr, y_reg_tr, y_cls_tr, X_va, y_reg_va, y_cls_va, epochs=epochs)

    te_pred, te_probs = model.predict(X_te)
    te_cls_pred = np.argmax(te_probs, axis=1)

    mae = float(np.mean(np.abs(te_pred - y_reg_te)))
    rmse = float(np.sqrt(np.mean((te_pred - y_reg_te) ** 2)))
    ss_res = float(np.sum((y_reg_te - te_pred) ** 2))
    ss_tot = float(np.sum((y_reg_te - np.mean(y_reg_te)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-8))
    cls_acc = float(np.mean(te_cls_pred == y_cls_te))

    cm = np.zeros((6, 6), dtype=int)
    for t_c, p_c in zip(y_cls_te, te_cls_pred):
        cm[int(t_c), int(p_c)] += 1

    perm_imp = compute_permutation_importance(model, X_te, y_reg_te)
    elapsed = round(time.perf_counter() - t0, 2)

    model.save(WEIGHTS_PATH)
    model.export_web_json(JS_WEIGHTS_PATH)

    param_count = int(sum(p.size for p in model.params.values()))
    report = {
        "model_name": "AeroNet Dual-Head Deep ANN",
        "architecture": "10 -> 64 (ReLU + Dropout 0.08) -> 32 (ReLU) -> [1 Regression AQI, 6 Softmax Category]",
        "total_parameters": param_count,
        "dataset_mode": dataset_mode,
        "dataset_label": dataset_label,
        "total_rows": n,
        "splits": {"train": len(X_tr), "validation": len(X_va), "test": len(X_te)},
        "epochs": epochs,
        "training_seconds": elapsed,
        "test_metrics": {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "r2": round(r2, 4),
            "category_accuracy_pct": round(cls_acc * 100.0, 2),
        },
        "confusion_matrix_6x6": cm.tolist(),
        "category_labels": [c["name"] for c in AQI_CATEGORIES],
        "permutation_importance": perm_imp,
        "epoch_history": history,
    }
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AeroNet Dual-Head ANN for Air Quality Prediction")
    parser.add_argument("--csv", type=str, default=None, help="Path to real UCI Beijing or Kaggle India CSV")
    parser.add_argument("--benchmark-rows", type=int, default=100000, help="Rows for offline synthetic benchmark")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs")
    args = parser.parse_args()
    res = train_and_evaluate(csv_path=args.csv, benchmark_rows=args.benchmark_rows, epochs=args.epochs)
    print(json.dumps({
        "dataset_label": res["dataset_label"],
        "total_parameters": res["total_parameters"],
        "training_seconds": res["training_seconds"],
        "test_metrics": res["test_metrics"],
        "top_features": res["permutation_importance"][:5],
    }, indent=2))
