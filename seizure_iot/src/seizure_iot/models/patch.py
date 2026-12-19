import io

import joblib
import numpy as np
from lightgbm import LGBMClassifier

from ..config import _wrap, load_config
from ..signal_processing import FEATURE_NAMES


class PatchModel:
    def __init__(self, cfg=None, feature_names=None, preprocess_state=None, seed=None, **params):
        self.cfg = cfg or load_config()
        self.params = {**self.cfg.patch.lgbm, **params}
        self.seed = self.cfg.seed if seed is None else seed
        self.feature_names = list(feature_names or FEATURE_NAMES)
        self.preprocess_state = preprocess_state
        self.model = None

    def fit(self, X, y):
        p = dict(self.params)
        pw = p.pop("pos_weight", "balanced")
        y = np.asarray(y)
        if pw == "balanced":
            pw = (y == 0).sum() / max((y == 1).sum(), 1)
        self.model = LGBMClassifier(**p, scale_pos_weight=float(pw), random_state=self.seed,
                                    deterministic=True, force_row_wise=True, verbose=-1)
        self.model.fit(np.asarray(X, np.float32), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, np.float32))[:, 1].astype(np.float32)

    def set_n_jobs(self, n):
        self.model.set_params(n_jobs=n)
        return self

    def _dump(self):
        return dict(model=self.model, feature_names=self.feature_names, config=dict(self.cfg),
                    params=self.params, seed=self.seed, preprocess_state=self.preprocess_state)

    def save(self, path, **extra):
        joblib.dump({**self._dump(), **extra}, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        m = cls(_wrap(d["config"]), d["feature_names"], d["preprocess_state"], d["seed"])
        m.params, m.model = d["params"], d["model"]
        return m

    def size_report(self):
        df = self.model.booster_.trees_to_dataframe()
        leaves = int(df["split_feature"].isna().sum())
        internal = len(df) - leaves
        b = self.cfg.patch.mcu
        node_b = b.threshold_b + b.feature_b + 2 * b.child_b
        buf = io.BytesIO()
        joblib.dump(self._dump(), buf)
        return dict(n_trees=int(df["tree_index"].nunique()), n_nodes=len(df), n_leaves=leaves,
                    joblib_bytes=buf.tell(), mcu_bytes_est=internal * node_b + leaves * b.leaf_b,
                    mcu_assumption=f"{node_b} B/internal node ({b.threshold_b} thr + {b.feature_b} feat "
                                   f"+ 2x{b.child_b} child), {b.leaf_b} B/leaf value")
