"""Resource telemetry for every pipeline step (protocol section 6, resources family; reporting rule: classical and
quantum costs reported separately).

Telemetry(task_dir) collects three things for one task attempt:
  * hardware: host, CPU model, logical CPUs present and allocated (affinity), RAM, the cgroup memory limit,
    the Slurm allocation (job, array task, partition, node, CPUs, memory) and the BLAS / OpenMP thread pools;
  * steps: one record per pipeline step (`with tel.step("dr_fit", R=4, dr="pca"):`) with wall time, CPU time
    (user + system, all threads), CPU efficiency = CPU time / (wall x allocated CPUs), RSS at start and end, the
    peak RSS reached during the step, and the thread count;
  * timeline: RSS, CPU % and threads sampled every `interval` seconds by a background thread, for the whole attempt.
It writes hardware_<attempt>.json, steps_<attempt>.parquet, timeline_<attempt>.parquet and, at the end,
thread_pools_<attempt>.json into <task>/telemetry/
(a subfolder, so the result readers' R*.parquet pattern never sees them). Attempts are numbered 1, 2, ... per task
folder. Steps and timeline are flushed after every R and every `flush_every` seconds, so an attempt stopped by the
wall-time limit keeps its record. CPU time and memory include child processes (e.g. joblib workers).

Settings, all [decision] (no library source; chosen for overhead below 0.1 % of a task): memory polled every 0.5 s
for step peaks, a timeline record every 5 s, a flush every 300 s.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

try:
    import psutil
except ImportError:          # telemetry degrades to /proc and resource without psutil
    psutil = None

GB = 1e9
POLL_S, TIMELINE_S, FLUSH_S = 0.5, 5.0, 300.0          # [decision], see the module docstring


def _children():
    try:
        return psutil.Process().children(recursive=True) if psutil else []
    except Exception:
        return []


def _rss_bytes() -> int:
    """Resident memory of this process plus its live child processes."""
    if psutil:
        total = psutil.Process().memory_info().rss
        for c in _children():
            try:
                total += c.memory_info().rss
            except Exception:
                pass
        return total
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _cpu_seconds() -> float:
    """User + system CPU of this process, of finished (reaped) children, and of live children."""
    t = os.times()
    total = t.user + t.system + t.children_user + t.children_system
    for c in _children():
        try:
            ct = c.cpu_times()
            total += ct.user + ct.system
        except Exception:
            pass
    return total


def _threads() -> int:
    return psutil.Process().num_threads() if psutil else threading.active_count()


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def allocated_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def cgroup_memory_limit_gb():
    """Memory limit of this process's own cgroup (the Slurm job step under cgroup v2 or v1), walking up to the
    nearest ancestor that sets one; None when unlimited or unreadable."""
    for line in (_read("/proc/self/cgroup") or "").splitlines():
        hid, ctrl, path = line.split(":", 2)
        if hid == "0" and ctrl == "":                              # cgroup v2
            base, fname = Path("/sys/fs/cgroup"), "memory.max"
        elif "memory" in ctrl.split(","):                          # cgroup v1
            base, fname = Path("/sys/fs/cgroup/memory"), "memory.limit_in_bytes"
        else:
            continue
        d = base / path.lstrip("/")
        while True:
            v = _read(d / fname)
            if v and v.isdigit() and int(v) < 2 ** 60:            # v1 reports "unlimited" as a huge number
                return round(int(v) / GB, 2)
            if d == base or base not in d.parents:
                break
            d = d.parent
    return None


def _thread_pools() -> list:
    try:
        from threadpoolctl import threadpool_info

        return [{"api": p.get("user_api"), "lib": p.get("internal_api"), "threads": p.get("num_threads")}
                for p in threadpool_info()]
    except Exception:
        return []


def hardware_info() -> dict:
    cpu_model = None
    info = _read("/proc/cpuinfo") or ""
    for line in info.splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
    mem_total = None
    for line in (_read("/proc/meminfo") or "").splitlines():
        if line.startswith("MemTotal"):
            mem_total = int(line.split()[1]) * 1024 / GB
    slurm = {k: os.environ.get(k) for k in (
        "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST",
        "SLURMD_NODENAME", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_JOB_ACCOUNT")}
    pools = _thread_pools()
    return {
        "host": socket.gethostname(), "platform": platform.platform(), "python": platform.python_version(),
        "cpu_model": cpu_model, "logical_cpus": os.cpu_count(), "allocated_cpus": allocated_cpus(),
        "ram_total_gb": round(mem_total, 2) if mem_total else None,
        "cgroup_memory_limit_gb": cgroup_memory_limit_gb(),
        "slurm": slurm, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "thread_pools": pools,
        "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


class Telemetry:
    def __init__(self, task_dir=None, attempt: int | None = None, interval: float = TIMELINE_S,
                 flush_every: float = FLUSH_S):
        self.dir = Path(task_dir) / "telemetry" if task_dir else None
        self.attempt = attempt if attempt is not None else (Telemetry.attempts(task_dir) + 1 if task_dir else 1)
        self.interval = interval
        self.flush_every = flush_every
        self.steps: list[dict] = []
        self.timeline: list[dict] = []
        self.ncpu = allocated_cpus()
        self._t0 = time.time()
        self._active: dict[int, int] = {}          # step id -> peak RSS seen while that step is open
        self._next_id = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()                  # sampler and main thread both flush
        self._sampler = threading.Thread(target=self._sample, daemon=True)
        self.hardware = hardware_info()
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / f"hardware_{self.attempt}.json").write_text(json.dumps(self.hardware, indent=1))
        self._sampler.start()

    # background sampling: memory every 0.5 s for the step peaks, a timeline record every `interval` seconds
    def _sample(self):
        last_t, last_cpu, last_flush = time.time(), _cpu_seconds(), time.time()
        while not self._stop.wait(POLL_S):
            rss = _rss_bytes()
            with self._lock:
                for k in self._active:
                    self._active[k] = max(self._active[k], rss)
            now = time.time()
            if now - last_t >= self.interval:
                cpu = _cpu_seconds()
                with self._lock:
                    self.timeline.append({"t": round(now - self._t0, 2), "rss_gb": rss / GB,
                                          "cpu_pct": 100 * (cpu - last_cpu) / max(now - last_t, 1e-9),
                                          "threads": _threads()})
                last_t, last_cpu = now, cpu
            if self.dir and now - last_flush >= self.flush_every:   # a job killed at the wall-time limit keeps it
                try:
                    self.flush()
                except Exception:
                    pass
                last_flush = now

    @contextmanager
    def step(self, name: str, **context):
        rss0, cpu0, t0 = _rss_bytes(), _cpu_seconds(), time.perf_counter()
        with self._lock:
            sid = self._next_id
            self._next_id += 1
            self._active[sid] = rss0
        rec = {"step": name, **context, "start_s": round(time.time() - self._t0, 3), "status": "ok"}
        try:
            yield rec
        except Exception as e:
            rec["status"] = f"failed: {type(e).__name__}"
            raise
        finally:
            wall, cpu, rss1 = time.perf_counter() - t0, _cpu_seconds() - cpu0, _rss_bytes()
            with self._lock:
                peak = max(self._active.pop(sid), rss1)
            # below 0.5 s the 10 ms CPU clock makes the ratio noise, so it is left empty [decision]
            eff = cpu / (wall * self.ncpu) if wall >= 0.5 else None
            rec.update(wall_s=wall, cpu_s=cpu, cpu_efficiency=eff,
                       rss_start_gb=rss0 / GB, rss_end_gb=rss1 / GB, step_peak_rss_gb=peak / GB,
                       threads=_threads())
            self.steps.append(rec)

    def flush(self):
        if not self.dir:
            return
        with self._flush_lock:
            for name, rows in (("steps", self.steps), ("timeline", self.timeline)):
                with self._lock:
                    data = list(rows)
                if data:
                    p = self.dir / f"{name}_{self.attempt}.parquet"
                    tmp = p.with_suffix(".parquet.tmp")
                    pd.DataFrame(data).to_parquet(tmp)
                    os.replace(tmp, p)

    def summary(self) -> dict:
        s = pd.DataFrame(self.steps)
        out = {"allocated_cpus": self.ncpu, "wall_s": round(time.time() - self._t0, 1)}
        if not s.empty:
            out["cpu_s"] = round(float(s.loc[s.step != "task", "cpu_s"].sum()), 1)
            out["peak_rss_gb"] = round(float(s.step_peak_rss_gb.max()), 3)
            out["seconds_by_step"] = {k: round(float(v), 1) for k, v in s.groupby("step").wall_s.sum().items()}
        return out

    @staticmethod
    def attempts(task_dir) -> int:
        return len(list((Path(task_dir) / "telemetry").glob("hardware_*.json")))

    @staticmethod
    def totals(task_dir) -> dict:
        """Resources summed over every attempt of a task (including attempts killed at the wall-time limit, whose
        timeline gives the wall time and peak memory even where the last steps were not closed)."""
        d = Path(task_dir) / "telemetry"
        attempts = sorted(int(p.stem.split("_")[1]) for p in d.glob("hardware_*.json"))
        out = {"attempts": len(attempts)}
        wall, peak, steps = 0.0, 0.0, []
        for k in attempts:            # wall = last timeline sample or end of last closed step, whichever is later
            end = 0.0
            if (tp := d / f"timeline_{k}.parquet").exists():
                t = pd.read_parquet(tp)
                end, peak = max(end, float(t.t.max())), max(peak, float(t.rss_gb.max()))
            if (sp := d / f"steps_{k}.parquet").exists():
                st = pd.read_parquet(sp)
                steps.append(st)
                end, peak = max(end, float((st.start_s + st.wall_s).max())), max(peak, float(st.step_peak_rss_gb.max()))
            wall += end
        if attempts:
            out["wall_s_all_attempts"] = round(wall, 1)
            out["peak_rss_gb_all_attempts"] = round(peak, 3)
        if steps:
            s = pd.concat(steps, ignore_index=True)
            s = s[s.step != "task"]
            out["cpu_s_all_attempts"] = round(float(s.cpu_s.sum()), 1)   # closed steps only
            out["seconds_by_step_all_attempts"] = {k: round(float(v), 1) for k, v in s.groupby("step").wall_s.sum().items()}
        return out

    def close(self):
        self._stop.set()
        self._sampler.join(timeout=2 * self.interval)
        self.flush()
        if self.dir:            # the pools of every library the task loaded (the hardware file predates most of them)
            (self.dir / f"thread_pools_{self.attempt}.json").write_text(json.dumps(_thread_pools(), indent=1))
