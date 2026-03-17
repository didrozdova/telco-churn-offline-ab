import numpy as np
from sklearn.metrics import roc_auc_score, log_loss
from typing import Callable, Dict
from pathlib import Path
import json

ART_A = Path("artifacts/model_a")
ART_B = Path("artifacts/model_b")
OUT_DIR = Path("artifacts/ab_offline")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOT = 5000
N_PERM = 5000
RANDOM_SEED = 42


def load_preds(art_dir: str, target="val_y.npy", preds="val_proba.npy"):
    return np.load(art_dir/target).astype(int), np.load(art_dir/preds).astype(float)

y_a, p_a = load_preds(ART_A)
y_b, p_b = load_preds(ART_B)

assert y_a.shape == y_b.shape
assert np.array_equal(y_a, y_b)

assert p_a.shape == p_b.shape
assert p_a.min() >= 0 and p_a.max() <= 1
assert p_b.min() >= 0 and p_b.max() <= 1

def auc(y: np.array, p: np.array):
    return roc_auc_score(y, p)

def ll(y: np.array, p: np.array):
    return log_loss(y, p, labels=[0,1])

auc_a = auc(y_a, p_a)
auc_b = auc(y_b, p_b)

ll_a = ll(y_a, p_a)
ll_b = ll(y_b, p_b)

delta_auc_obs = auc_b - auc_a
delta_ll_obs = ll_b - ll_a

metrics_b_a = {"auc_a": auc_a, "auc_b": auc_b, "ll_a": ll_a, "ll_b": ll_b, "delta_auc_obs": delta_auc_obs, "delta_ll_obs": delta_ll_obs}

def bootstrap_ci_delta(y: np.array, p_a: np.array, p_b: np.array, metric_fn: Callable[[np.ndarray, np.ndarray], float], n_boot: int, seed: int) -> Dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    skipped = 0
    n_boot_valid = 0
    deltas = list()
    needs_two_classes = (metric_fn is auc)
    while n_boot_valid < n_boot:
        idx = rng.integers(0, n, size=n)
        y_boot = y[idx]

        if needs_two_classes and np.unique(y_boot).size != 2:
            skipped += 1
            continue
        
        n_boot_valid += 1

        p_a_b = p_a[idx]
        p_b_b = p_b[idx]
        deltas.append(metric_fn(y_boot, p_b_b) - metric_fn(y_boot, p_a_b))

    deltas = np.asarray(deltas, dtype=float)
    ci_low = np.quantile(deltas, 0.025)
    ci_high = np.quantile(deltas, 0.975)
    deltas_mean = np.mean(deltas)
    deltas_std = np.std(deltas)

    return {"ci_low": ci_low, "ci_high": ci_high, "mean": deltas_mean, "std": deltas_std, "n_valid": n_boot_valid, "n_skipped": skipped}

def permutation_test_delta(y: np.array, p_a: np.array, p_b: np.array, metric_fn: Callable[[np.ndarray, np.ndarray], float], n_perm: int, seed: int) -> Dict:
    delta_perm = list()
    rng = np.random.default_rng(seed)
    n = len(y)
    for _ in range(n_perm):
        mask = rng.random(n) < 0.5
        p1 = np.where(mask, p_a, p_b)
        p2 = np.where(mask, p_b, p_a)
        delta_perm.append(metric_fn(y, p2) - metric_fn(y, p1))

    delta_perm = np.array(delta_perm, dtype=float)
    delta_obs = metric_fn(y, p_b) - metric_fn(y, p_a)
    count = np.sum(abs(delta_perm) >= abs(delta_obs))
    p_value = (count + 1)/(n_perm + 1)

    delta_perm_mean = np.mean(delta_perm)
    delta_perm_std = np.std(delta_perm)

    return {"delta_obs": delta_obs, "p_value": p_value, "n_perm": n_perm, "delta_perm_mean": delta_perm_mean, "delta_perm_std": delta_perm_std}


bootstrap_ci_delta_auc = bootstrap_ci_delta(y_a, p_a, p_b, auc, N_BOOT, RANDOM_SEED)
bootstrap_ci_delta_ll = bootstrap_ci_delta(y_a, p_a, p_b, ll, N_BOOT, RANDOM_SEED)
permutation_test_auc = permutation_test_delta(y_a, p_a, p_b, auc, N_PERM, RANDOM_SEED)
permutation_test_ll = permutation_test_delta(y_a, p_a, p_b, ll, N_PERM, RANDOM_SEED)

metrics_ab = {
              "settings": {"n_boot": N_BOOT, "n_perm": N_PERM, "seed": RANDOM_SEED},
              "model_a": {"auc": auc_a,"logloss": ll_a},
              "model_b": {"auc": auc_b,"logloss": ll_b},
              "delta": {"auc": delta_auc_obs,"logloss": delta_ll_obs},
              "bootstrap": {"bootstrap_ll": bootstrap_ci_delta_ll, "bootstrap_auc": bootstrap_ci_delta_auc},
              "permutation_test": {"permutation_test_ll":permutation_test_ll, "permutation_test_auc": permutation_test_auc}
              }

(OUT_DIR / "compare_a_vs_b.json").write_text(json.dumps(metrics_ab, indent=2), encoding="utf-8")