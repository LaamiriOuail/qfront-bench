"""Step telemetry: per-step time, CPU and own peak memory; hardware record; totals over attempts."""
import json
import time

import numpy as np
import pandas as pd

from qfront.telemetry import Telemetry, hardware_info


def test_hardware_record():
    h = hardware_info()
    assert h["allocated_cpus"] >= 1 and h["host"] and "slurm" in h and isinstance(h["thread_pools"], list)


def test_step_peak_is_per_step(tmp_path):
    tel = Telemetry(tmp_path, attempt=1, interval=0.2)
    with tel.step("big"):
        a = np.ones(int(4e8 / 8))                 # ~0.4 GB held for a second
        time.sleep(1.2)
        del a
    with tel.step("small"):
        time.sleep(1.2)
    tel.close()
    big, small = tel.steps
    assert big["step_peak_rss_gb"] - big["rss_start_gb"] > 0.3
    assert small["step_peak_rss_gb"] < big["step_peak_rss_gb"] - 0.3     # not the running process maximum
    assert big["wall_s"] > 1.0 and 0 <= small["cpu_efficiency"] < 1
    with tel.step("tiny"):
        pass
    assert tel.steps[-1]["cpu_efficiency"] is None
    for f in ("hardware_1.json", "steps_1.parquet", "timeline_1.parquet"):
        assert (tmp_path / "telemetry" / f).exists()


def test_failed_step_is_recorded(tmp_path):
    tel = Telemetry(tmp_path, attempt=1)
    try:
        with tel.step("boom"):
            raise ValueError("x")
    except ValueError:
        pass
    tel.close()
    assert tel.steps[0]["status"] == "failed: ValueError"


def test_totals_sum_attempts(tmp_path):
    for k in (1, 2):
        tel = Telemetry(tmp_path, attempt=k, interval=0.2)
        with tel.step("work"):
            time.sleep(0.8)
        tel.close()
    t = Telemetry.totals(tmp_path)
    assert t["attempts"] == 2 and t["seconds_by_step_all_attempts"]["work"] > 1.5
    assert t["wall_s_all_attempts"] > 1.0


def test_default_attempts_are_sequential(tmp_path):
    for _ in range(2):
        Telemetry(tmp_path).close()
    assert sorted(p.name for p in (tmp_path / "telemetry").glob("hardware_*.json")) == ["hardware_1.json",
                                                                                      "hardware_2.json"]


def test_concurrent_flush_is_safe(tmp_path):
    import threading
    tel = Telemetry(tmp_path, attempt=1)
    for i in range(200):
        tel.steps.append({"step": "x", "wall_s": 0.0, "i": i})
    errors = []

    def worker():
        try:
            for _ in range(30):
                tel.flush()
        except Exception as e:
            errors.append(e)
    th = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    tel.close()
    assert not errors and len(pd.read_parquet(tmp_path / "telemetry" / "steps_1.parquet")) == 200


def test_killed_attempt_counts_in_totals(tmp_path):
    from qfront.campaign import resource_tables
    task = tmp_path / "results" / "a__s1__pca"
    tel = Telemetry(task, interval=0.5)          # attempt 1 is "killed": no task step closes
    with tel.step("quantum_tune"):
        time.sleep(1.2)
    tel.close()
    tel = Telemetry(task)                        # attempt 2 finishes
    with tel.step("task"):
        time.sleep(0.6)
    tel.close()
    bt = resource_tables(tmp_path)["by_task"]
    assert int(bt.loc["a__s1__pca", "attempts"]) == 2 and bt.loc["a__s1__pca", "wall_h"] * 3600 > 1.6


def test_cgroup_limit_reader_does_not_fail():
    from qfront.telemetry import cgroup_memory_limit_gb
    v = cgroup_memory_limit_gb()
    assert v is None or v > 0
