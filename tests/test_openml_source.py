"""OpenML is read from openml.org, not from sklearn's built-in api.openml.org (protocol section 5; [decision])."""
from sklearn.datasets import _openml

from qfront.data import loaders


def test_sklearn_endpoints_point_at_the_configured_host(monkeypatch):
    for name in loaders.OPENML_ENDPOINTS:
        monkeypatch.setattr(_openml, name, getattr(_openml, name))        # restored after the test
    loaders.use_openml_host("https://example.org/")
    assert _openml._DATA_INFO.format(7) == "https://example.org/api/v1/json/data/7"
    assert _openml._DATA_FEATURES.format(7) == "https://example.org/api/v1/json/data/features/7"
    assert _openml._DATA_QUALITIES.format(7) == "https://example.org/api/v1/json/data/qualities/7"


def test_default_host(monkeypatch):
    monkeypatch.delenv("QFRONT_OPENML_URL", raising=False)
    assert loaders.openml_host() == "https://openml.org"
    monkeypatch.setenv("QFRONT_OPENML_URL", "https://mirror.example/")
    assert loaders.openml_host() == "https://mirror.example"


def test_a_cached_error_page_is_removed(tmp_path):
    import gzip

    base = tmp_path / "openml.org" / "api" / "v1" / "json" / "data"
    (base / "features").mkdir(parents=True)
    bad, good = base / "7.gz", base / "features" / "7.gz"
    bad.write_bytes(gzip.compress(b"<!doctype html><html></html>"))
    good.write_bytes(gzip.compress(b'{"data_features": {}}'))
    loaders.drop_bad_openml_cache(tmp_path, 7)
    assert not bad.exists() and good.exists()
