"""Train the measurement model: final recipe (e11) on the 96 TRAIN subjects only (sub-001..096), so live-system
measurements on val subjects (097..125) are honest. Feature columns and threshold are copied from the deployment
artifact (artifacts/patch_final.joblib), so both models share the same recipe.
Output: artifacts/patch_trainonly.joblib"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from e1c_context import context  # noqa: E402

from seizure_iot import config  # noqa: E402
from seizure_iot.config import load_config  # noqa: E402
from seizure_iot import feature_cache as cache  # noqa: E402

NEG_RATIO = 25


def main():
    cfg = load_config()
    final = joblib.load(config.ARTIFACTS / "patch_final.joblib")
    cols = np.asarray(final.get("columns", np.arange(195)))
    tr = [p for p in sorted((config.FEATURES / "seizeit2").glob("*/*.npz")) if cache.read_meta(p)["split"] == "train"]
    pool = ThreadPoolExecutor(6)
    lab = list(pool.map(lambda p: cache.load(p, ["y", "artifact", "sz_overlap"]), tr))
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
    p_neg = NEG_RATIO * n_pos / n_neg

    def sample(i):
        a, g = lab[i], np.random.default_rng(i)
        sel = ((a["y"] == 1) & ~a["artifact"]) | \
              ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
        if not sel.any():
            return np.zeros((0, len(cols)), np.float32), np.zeros(0, np.int8)
        F = cache.load(tr[i], ["features"])["features"]
        return np.hstack([F, context(F)]).astype(np.float32)[:, cols][sel], a["y"][sel].astype(np.int8)

    parts = list(pool.map(sample, range(len(tr))))
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    print("train sample", X.shape, int(y.sum()), flush=True)
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    model = LGBMClassifier(**lg, verbose=-1, random_state=cfg.seed, n_jobs=12,
                           scale_pos_weight=float((y == 0).sum() / y.sum())).fit(X, y).set_params(n_jobs=1)
    keep = {k: final[k] for k in ("threshold", "k_of_n", "context", "neg_ratio", "feedback", "bases", "columns")
            if k in final}
    joblib.dump(dict(model=model, **keep, trained_on="96 train subjects (sub-001..096), e11 recipe"),
                config.ARTIFACTS / "patch_trainonly.joblib")
    print("saved", config.ARTIFACTS / "patch_trainonly.joblib", "threshold", keep["threshold"], "columns", len(cols))


if __name__ == "__main__":
    main()
