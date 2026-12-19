import importlib

import pytest

from seizure_iot import config
from seizure_iot.config import load_config


@pytest.mark.parametrize("sub", ["seizeit2", "signal_processing", "feature_cache", "models", "eval", "system"])
def test_imports(sub):
    importlib.import_module(f"seizure_iot.{sub}")


def test_config_paths():
    assert config.PKG_ROOT.name == "seizure_iot"
    assert config.PROJECT_ROOT == config.PKG_ROOT.parent
    assert config.CONFIGS.is_dir()
    if not config.SEIZEIT2.exists():
        pytest.skip("data/seizeit2 not present")
    assert config.SEIZEIT2.is_dir()


def test_config():
    cfg = load_config()
    assert cfg.signal.fs == 256
    assert cfg.split.seizeit2.train == [1, 96]
    assert cfg.seed == 0


def test_overrides():
    cfg = load_config(**{"signal.fs": 128, "window.length_s": 2, "new.key": 1})
    assert cfg.signal.fs == 128
    assert cfg.window.length_s == 2
    assert cfg.new.key == 1
    assert load_config().signal.fs == 256
