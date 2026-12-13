"""Cost of the fidelity Gram matrix by exact MPS and by statevector (extension protocol X3, descriptive).

    python scripts/mps_scaling.py OUT.csv [--n 4 8 16 24 32] [--N 200] [--sv-max-gb 64]

Each (encoding, n, method) runs in a fresh process so that its peak memory (ru_maxrss) is its own. The statevector is
skipped when N x 2^n complex128 amplitudes exceed --sv-max-gb. Inputs are uniform on [-1, 1]^R, s = pi/4 (the core's
fixed first trial). One CPU thread (OMP/OPENBLAS/MKL_NUM_THREADS=1), as in the core runs.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

ENC_R = {"E2p": lambda n: 2 * n, "E5": lambda n: n, "E6": lambda n: n}


def one(enc: str, n: int, N: int, method: str) -> dict:
    from qfront.encodings.states import encode
    from qfront.kernels import mps
    from qfront.kernels import quantum as qk
    X = np.random.default_rng(n).uniform(-1, 1, (N, ENC_R[enc](n)))
    t0 = time.perf_counter()
    if method == "mps":
        M = mps.encode_mps(enc, X, np.pi / 4)
        t1 = time.perf_counter()
        K = mps.fqk_mps(M, M)
        bond = max(m.max_bond for m in M)
    else:
        S = encode(enc, X, np.pi / 4, batch=64)
        t1 = time.perf_counter()
        K = qk.fqk(S, S)
        bond = None
    t2 = time.perf_counter()
    return {"encoding": enc, "n_qubits": n, "N": N, "method": method, "states_s": t1 - t0, "gram_s": t2 - t1,
            "total_s": t2 - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "max_bond": bond, "trace_check": float(np.abs(np.diag(K) - 1).max())}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--n", type=int, nargs="+", default=[4, 8, 16, 24, 32])
    p.add_argument("--N", type=int, default=200)
    p.add_argument("--sv-max-gb", type=float, default=64.0)
    p.add_argument("--one", nargs=3, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.one:
        print(json.dumps(one(a.one[0], int(a.one[1]), a.N, a.one[2])))
        return
    import pandas as pd
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    rows = []
    for enc in ENC_R:
        for n in a.n:
            for method in ("mps", "statevector"):
                if method == "statevector" and a.N * 2**n * 16 / 1e9 > a.sv_max_gb:
                    rows.append({"encoding": enc, "n_qubits": n, "N": a.N, "method": method, "skipped": "memory"})
                    continue
                r = subprocess.run([sys.executable, __file__, a.out, "--N", str(a.N), "--one", enc, str(n), method],
                                   capture_output=True, text=True, env=env)
                rows.append(json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else
                            {"encoding": enc, "n_qubits": n, "N": a.N, "method": method, "error": r.stderr[-300:]})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
