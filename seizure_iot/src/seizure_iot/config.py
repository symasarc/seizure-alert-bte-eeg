"""Settings: configs/default.yaml (signal, window, features, model, paths...).
load_config() returns the settings; the folder paths are also available directly: config.DATA, config.SEIZEIT2, ..."""
import os
from pathlib import Path

import yaml

PKG_ROOT = Path(__file__).resolve().parents[2]          # seizure_iot/
PROJECT_ROOT = PKG_ROOT.parent                           # project/
CONFIGS = PKG_ROOT / "configs"


class Config(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __setattr__(self, k, v):
        self[k] = v


def _wrap(x):
    if isinstance(x, dict):
        return Config({k: _wrap(v) for k, v in x.items()})
    return x


def load_config(path=None, **overrides):
    with open(path or CONFIGS / "default.yaml", encoding="utf-8") as f:
        cfg = _wrap(yaml.safe_load(f))
    for key, val in overrides.items():
        *parents, last = key.split(".")
        node = cfg
        for p in parents:
            node = node.setdefault(p, Config())
        node[last] = val
    return cfg


_paths = load_config().paths
DATA = Path(os.environ.get("SA_DATA") or (PKG_ROOT / _paths.data).resolve())
SEIZEIT2 = DATA / "seizeit2"
FEATURES = DATA / "features"
RESULTS = Path(os.environ.get("SA_RESULTS") or PKG_ROOT / _paths.results)
ARTIFACTS = PKG_ROOT / _paths.artifacts
