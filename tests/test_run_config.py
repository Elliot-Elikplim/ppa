"""Run settings: the shipped production file loads and gives the 8-GPU shape. Negative controls: an unknown setting
and a sequence that does not hold whole documents per color are refused."""
import os

import pytest

from ppa_train.train.run_config import load_run_config, model_config

CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "validate-1b.toml")


def test_production_file_gives_the_8_gpu_shape():
    rc = load_run_config(CONFIG)
    c = model_config(rc, 8)
    assert (c.n_layers, c.dim, c.n_shares, c.vocab_size) == (19, 2048, 8, 100352)   # decision 0002
    assert rc.batch * rc.seq == 262_144 and rc.seq == 8192


def test_unknown_setting_refused(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text("learning_rate = 1e-3\n" + open(CONFIG, encoding="utf-8").read(), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown settings"):
        load_run_config(str(p))


def test_partial_documents_refused():
    rc = load_run_config(CONFIG, seq=500)
    with pytest.raises(ValueError, match="whole number of segments"):
        model_config(rc, 8)
