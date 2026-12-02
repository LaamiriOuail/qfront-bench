"""L0 data loaders (protocol section 5). Every loader returns (X: pandas.DataFrame, y: numpy int array in {0, 1}).

Sources (verified 2026-11-18):
    OpenML-CC18 tasks   sklearn.datasets.fetch_openml(data_id=...), ids in configs/datasets.csv
    credit card         UCI id 350 "Default of Credit Card Clients": 30 000 rows, 23 features, target Y (ucimlrepo)
    Fashion-MNIST       OpenML id 40996; binary task shirt (label 6) vs dress (label 3), as in Huang et al. 2021 (LR036)
    hidden manifold     generator of Bowles et al. 2024 (LR130), settings in configs/hidden_manifold.yaml
Downloads are cached under QFRONT_DATA_HOME (default ./data_cache), which is git-ignored.

OpenML is read from https://openml.org [decision, 2026-12-02]: scikit-learn 1.8 has api.openml.org built in, and that
host answered with an HTML page instead of the API. The API paths, the files and the cache layout are the same, and
scikit-learn still checks each downloaded file against the MD5 sum in OpenML's description. QFRONT_OPENML_URL
overrides the host.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from qfront.data import qml_benchmarks_hidden_manifold as qmlb

ROOT = Path(__file__).resolve().parents[3]


def _configs_dir() -> Path:
    """QFRONT_CONFIGS, else the repository's configs/ (editable or source checkout), else ./configs."""
    env = os.environ.get("QFRONT_CONFIGS")
    for cand in ([Path(env)] if env else []) + [ROOT / "configs", Path.cwd() / "configs"]:
        if (cand / "phase1.yaml").exists():
            return cand
    raise FileNotFoundError("configs/ not found: set QFRONT_CONFIGS or run from the repository root")


CONFIGS = _configs_dir()
DATA_HOME = Path(os.environ.get("QFRONT_DATA_HOME", Path.cwd() / "data_cache"))


def _binary(y) -> np.ndarray:
    """Map a two-class target to {0, 1}; the minority class becomes 1 (decision)."""
    y = pd.Series(np.asarray(y)).astype(str)
    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError(f"expected 2 classes, got {len(counts)}")
    return (y == counts.index[-1]).to_numpy(dtype=int)


OPENML_ENDPOINTS = {"_DATA_INFO": "/api/v1/json/data/{}", "_DATA_FEATURES": "/api/v1/json/data/features/{}",
                    "_DATA_QUALITIES": "/api/v1/json/data/qualities/{}"}


def openml_host() -> str:
    return os.environ.get("QFRONT_OPENML_URL", "https://openml.org").rstrip("/")


def use_openml_host(host: str) -> None:
    """Point scikit-learn's OpenML endpoints at `host`. They are private names, so a scikit-learn that renames them
    must fail loudly here rather than fall back to the built-in host."""
    from sklearn.datasets import _openml

    for name, path in OPENML_ENDPOINTS.items():
        if not hasattr(_openml, name):
            raise RuntimeError(f"scikit-learn no longer has _openml.{name}; adapt qfront.data.loaders")
        setattr(_openml, name, host.rstrip("/") + path)


def drop_bad_openml_cache(data_home: Path, data_id: int) -> None:
    """scikit-learn caches whatever the API answers, under the URL path alone, so an error page stays there and breaks
    every later load, from any host. Remove this dataset's cached API answers that are not JSON."""
    base = Path(data_home) / "openml.org" / "api" / "v1" / "json" / "data"
    for f in (base / f"{data_id}.gz", base / "features" / f"{data_id}.gz", base / "qualities" / f"{data_id}.gz"):
        if f.exists():
            try:
                json.loads(gzip.decompress(f.read_bytes()))
            except (OSError, EOFError, ValueError):
                f.unlink(missing_ok=True)


def _fetch_openml(data_id: int):
    from sklearn.datasets import fetch_openml

    use_openml_host(openml_host())
    drop_bad_openml_cache(DATA_HOME / "openml" / "openml", data_id)       # sklearn adds the second "openml"
    return fetch_openml(data_id=int(data_id), as_frame=True, data_home=str(DATA_HOME / "openml"), parser="auto")


def load_openml(data_id: int):
    b = _fetch_openml(data_id)
    return b.data, _binary(b.target)


def _credit_card_table() -> pd.DataFrame:
    """UCI id 350, fetched once and cached as parquet in DATA_HOME (compute nodes need no internet access).
    Columns: the 23 features, __id__ (the UCI row ID) and __target__."""
    path = DATA_HOME / "uci" / "uci_350_default_of_credit_card_clients_v2.parquet"
    if not path.exists():
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=350)
        df = ds.data.features.copy()
        df["__id__"] = ds.data.ids.iloc[:, 0].to_numpy()
        df["__target__"] = ds.data.targets.iloc[:, 0].to_numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp)
        os.replace(tmp, path)
    return pd.read_parquet(path)


def load_credit_card(keep_id: bool = False):
    """The 23 features (plus the ID column if keep_id, for the LR051 replication variants) and the binary target."""
    df = _credit_card_table()
    X = df.drop(columns=["__target__"] + ([] if keep_id else ["__id__"]))
    if keep_id:
        X = X.rename(columns={"__id__": "ID"})[["ID"] + [c for c in X.columns if c != "__id__"]]
    return X, _binary(df["__target__"])


def load_fashion_mnist_shirt_dress():
    b = _fetch_openml(40996)
    keep = b.target.astype(str).isin(["3", "6"]).to_numpy()
    X = b.data.loc[keep].reset_index(drop=True)
    y = (b.target.astype(str)[keep] == "6").to_numpy(dtype=int)  # 1 = shirt, 0 = dress
    return X, y


def load_hidden_manifold(manifold_dimension: int):
    cfg = yaml.safe_load(open(CONFIGS / "hidden_manifold.yaml"))
    np.random.seed(cfg["seed"])  # the vendored generator uses NumPy's global RNG (LR130's seed 3)
    X, y = qmlb.generate_hidden_manifold_model(cfg["n_samples"], cfg["n_features"], manifold_dimension)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]), (y > 0).astype(int)


def dataset_source(name: str) -> dict:
    """Where a registry dataset comes from, recorded in every result row (protocol section 5, rule 1).
    Unknown names (tests, ad-hoc data) give empty values."""
    table = pd.read_csv(CONFIGS / "datasets.csv")
    core = table[(table.dataset == name) & table.role.astype(str).str.startswith("core suite")]
    if len(core):
        i = int(core.openml_data_id.iloc[0])
        return {"openml_data_id": i, "data_source": f"openml:{i}"}
    fixed = {"default-of-credit-card-clients": (None, "uci:350"),
             "fashion-mnist-shirt-vs-dress": (40996, "openml:40996, classes 6 (shirt) vs 3 (dress)"),
             "hidden-manifold-m4-D256": (None, "generated: configs/hidden_manifold.yaml, m = 4"),
             "hidden-manifold-m12-D256": (None, "generated: configs/hidden_manifold.yaml, m = 12")}
    i, src = fixed.get(name, (None, None))
    return {"openml_data_id": i, "data_source": src}


def dataset_registry() -> dict:
    """name -> zero-argument loader, for the 26 datasets of the protocol."""
    reg = {}
    table = pd.read_csv(CONFIGS / "datasets.csv")
    for _, r in table.iterrows():
        if str(r["role"]).startswith("core suite"):
            reg[r["dataset"]] = (lambda i=int(r["openml_data_id"]): load_openml(i))
    reg["default-of-credit-card-clients"] = load_credit_card
    reg["fashion-mnist-shirt-vs-dress"] = load_fashion_mnist_shirt_dress
    reg["hidden-manifold-m4-D256"] = lambda: load_hidden_manifold(4)
    reg["hidden-manifold-m12-D256"] = lambda: load_hidden_manifold(12)
    return reg
