"""Measure what the C1 core costs on this machine (protocol section 10), before any production money is spent.

  python scripts/bench_cloud.py --device cuda --price-gpu 1.79 --price-core 0.051 [--full-task] [--R 16]

1. Kernel builds: for E5 and E6, one bandwidth as the pipeline does it (train x train, validation x train, RDM
   features; at most 2 000 validation rows), plus one test block. Extrapolated to the 182 400 builds at 20 seeds
   (20 trials, 8 DR arms) and to the test blocks (up to one per model and cell: an upper bound).
2. --full-task: one complete task (hidden-manifold m = 4, PCA, all R and encodings, 20 trials), with the time split
   into simulated-encoding work (the step that uses the GPU, SVM fits included) and everything else. One dataset and
   one arm: not a forecast for the larger datasets or the slower arms.
Random inputs in step 1: the cost does not depend on the values.
"""
import argparse
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--device", default="cuda", choices=["numpy", "cpu", "cuda"])
p.add_argument("--price-gpu", type=float, required=True, help="price per hour of the machine used for step 1")
p.add_argument("--price-core", type=float, default=0.051, help="price per CPU core-hour for the rest")
p.add_argument("--R", type=int, default=16)
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--full-task", action="store_true")
a = p.parse_args()
os.environ["QFRONT_DEVICE"] = a.device

from qfront.models import KernelBuilder  # noqa: E402
from qfront.pipeline import _device  # noqa: E402

_device()
print(f"{platform.processor()} {os.cpu_count()} logical CPUs, device {a.device}")
if a.device == "cuda":
    import torch
    print(torch.cuda.get_device_name(0), "torch", torch.__version__)
rng = np.random.default_rng(0)
Z = [rng.uniform(-1, 1, (n, a.R)) for n in (1000, 2000, 2000)]
build, test = {}, {}
for enc in ("E5", "E6"):
    b = KernelBuilder(enc, *Z, device=a.device)
    b.compute(0.5, "tr"), b.compute(0.5, "va")                  # warm-up, not timed
    tb, tt = [], []
    for i in range(a.repeats):
        s = 0.6 + 0.1 * i
        t = time.perf_counter(); b.compute(s, "tr"); b.compute(s, "va"); tb.append(time.perf_counter() - t)
        t = time.perf_counter(); b.compute(s, "te"); tt.append(time.perf_counter() - t)
    build[enc], test[enc] = float(np.median(tb)), float(np.median(tt))
    print(f"{enc} R={a.R}: build {build[enc]:.2f} s (min {min(tb):.2f}, max {max(tb):.2f}); test block {test[enc]:.2f} s")
if a.device == "cuda":
    print(f"GPU peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
for n_core in (10, 20, 30):
    tasks = (26 * n_core + 5 * 10) * 8
    # the test block may need its training states rebuilt: counted as one extra build per model
    sec = sum(tasks * (20 * build[e] + 2 * (test[e] + build[e])) for e in build)
    print(f"n_core={n_core}: {tasks} tasks, R={a.R} kernels {sec / 3600:,.0f} machine-hours = "
          f"${sec / 3600 * a.price_gpu:,.0f} (one process, upper bound on rows)")

if a.full_task:
    import pandas as pd
    import yaml

    from qfront.data.loaders import CONFIGS, dataset_registry
    from qfront.kernels.quantum import SIMULATED
    from qfront.pipeline import run_task

    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    X, y = dataset_registry()["hidden-manifold-m4-D256"]()
    with tempfile.TemporaryDirectory() as d:
        t = time.perf_counter()
        df = run_task("hidden-manifold-m4-D256", X, y, 1, "pca", cfg, checkpoint_dir=Path(d) / "task")
        wall = time.perf_counter() - t
        st = pd.concat([pd.read_parquet(f) for f in (Path(d) / "task" / "telemetry").glob("steps_*.parquet")])
    sim = st[(st.step == "quantum_tune") & st.encoding.isin(SIMULATED)]
    rest = st.drop(sim.index) if st.index.is_unique else st[~((st.step == "quantum_tune") & st.encoding.isin(SIMULATED))]
    print(f"full task: {wall / 60:.1f} min; simulated encodings {sim.wall_s.sum() / 60:.1f} min wall; rest "
          f"{rest.cpu_s.sum() / 3600:.2f} core-hours; rows not ok: {(df.status != 'ok').sum()}")
    for n_core in (10, 20, 30):
        tasks = (26 * n_core + 5 * 10) * 8
        g, c = tasks * sim.wall_s.sum() / 3600, tasks * rest.cpu_s.sum() / 3600
        print(f"n_core={n_core}: at this task's cost, {g:,.0f} GPU-machine hours (${g * a.price_gpu:,.0f}) + "
              f"{c:,.0f} core-hours (${c * a.price_core:,.0f}) = ${g * a.price_gpu + c * a.price_core:,.0f}")
