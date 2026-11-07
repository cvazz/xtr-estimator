"""Cache-policy tests for the f000 name-keyed cache (step-2 verification).

Uses a counted dummy compute so these stay fast and independent of the heavy
f000 optimization. The numerical equivalence of prepare.estimate_f000 to the
legacy processing.estimate_absolute_densities is verified separately (live) and
documented in REORG_PLAN.md.
"""

import pytest

from xtr_estimator import cache
from xtr_estimator.config import RunSettings


def _naming(policy, out):
    return RunSettings(name_machine="t", output_folder=str(out), cache=policy)


def test_cache_key_legacy_format():
    assert (
        cache.cache_key("/a/b/scaled-test-data.mtz", "F_off", 1.6)
        == "scaled-test-data_F_off_1.6000"
    )


def test_reuse_computes_once(tmp_path):
    cache.clear_memo()
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"f000": 1.0}

    n = _naming("reuse", tmp_path)
    cache.cached_json(n, "k", compute)  # compute + write
    cache.cached_json(n, "k", compute)  # in-memory hit
    cache.clear_memo()
    cache.cached_json(n, "k", compute)  # disk hit
    assert calls["n"] == 1


def test_recompute_always(tmp_path):
    cache.clear_memo()
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"f000": 1.0}

    n = _naming("recompute", tmp_path)
    cache.cached_json(n, "k", compute)
    cache.cached_json(n, "k", compute)
    assert calls["n"] == 2


def test_off_no_disk_no_memo(tmp_path):
    cache.clear_memo()
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"f000": 1.0}

    n = _naming("off", tmp_path)
    cache.cached_json(n, "k", compute)
    cache.cached_json(n, "k", compute)
    assert calls["n"] == 2
    assert not (tmp_path / "t" / "cache" / "k.json").exists()


def test_values_coerced_to_float(tmp_path):
    import json

    cache.clear_memo()
    n = _naming("reuse", tmp_path)
    cache.cached_json(n, "k", lambda: {"f000": 3})
    with open(tmp_path / "t" / "cache" / "k.json") as f:
        data = json.load(f)
    assert isinstance(data["f000"], float)
