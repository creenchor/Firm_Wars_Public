"""
parallel_runner.py

Run a function over many tasks using either:
  - local torch.multiprocessing (spawn)
  - Dask workers launched via SLURM (dask-jobqueue)

Example:
    from parallel_runner import run_tasks

    # Your function (top-level, picklable)
    def collect_trajectory_world(param_a, param_b):
        with torch.no_grad():
            ...
            return result  # ideally CPU / picklable, or use postprocess

    tasks = [(a, b) for (a, b) in iterable_of_params]
    results = run_tasks(
        func=collect_trajectory_world,
        args_list=tasks,
        num_workers=64,
        backend="dask",  # or "mp"
        dask_options=dict(
            queue="cpu",
            cores=4,
            memory="8GB",
            walltime="01:00:00",
            job_extra_directives=["--account=youracct"],
            env_extra=["source ~/.bashrc", "conda activate myenv"],
            adapt=False,  # set True to use adaptive scaling
        ),
        postprocess="detach_clone_cpu",  # or a custom callable
    )
"""

from __future__ import annotations
from typing import Any, Callable, Iterable, List, Sequence, Tuple, Union, Optional
import os
import sys
import math

# --- Optional torch-friendly postprocessing helpers -------------------------
def _detach_clone_cpu(x: Any) -> Any:
    """Best-effort conversion for torch tensors or sequences of them."""
    try:
        import torch  # optional
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().clone()
    except Exception:
        pass
    return x

def _materialize_iter(x: Any) -> Any:
    """If x is a generator/iterator, turn it into a list."""
    try:
        from collections.abc import Iterable as _Iter
        if isinstance(x, _Iter) and not isinstance(x, (bytes, str, dict, list, tuple, set)):
            return list(x)
    except Exception:
        pass
    return x

def _default_postprocess(obj: Any) -> Any:
    """Make typical RL/torch results safer to serialize/return."""
    obj = _materialize_iter(obj)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_detach_clone_cpu(el) for el in obj)
    if isinstance(obj, dict):
        return {k: _detach_clone_cpu(v) for k, v in obj.items()}
    return _detach_clone_cpu(obj)

# Expose a selector for convenience
POSTPROCESS_PRESETS = {
    "detach_clone_cpu": _default_postprocess
}

# --- DASK Options -------------------------
dask_options_default = {
    "queue": "short",
    "processes": 1,
    "cores": 8,
    "job_cpu": 8,
    "job_script_prologue": [
                    "source ~/.bashrc || true",
                    "conda activate test_env",
                    "export OMP_NUM_THREADS=1",
                    "export MKL_NUM_THREADS=1",
                    "export OPENBLAS_NUM_THREADS=1",
                    "export NUMEXPR_NUM_THREADS=1",
                    "export OMP_SCHEDULE=STATIC",
                    "export OMP_PROC_BIND=CLOSE",
                            ],
    "local_directory": "scratch/$SLURM_JOB_ID/dask",
    "log_directory": "slurm_logs/dask",
    "worker_extra_args": ["--nthreads", "1", "--no-nanny"],
    "job_extra_directives":
        ["--nodes=1",
         "--ntasks=1",
         "--cpus-per-task=1",
         "--hint=nomultithread",
         "--mem-bind=local"
         ],
}

# --- Public API --------------------------------------------------------------
def run_tasks(
    func: Callable[..., Any],
    args_list: Iterable[Union[Tuple[Any, ...], Any]],
    num_workers: int,
    backend: str = "mp",
    postprocess: Optional[Union[str, Callable[[Any], Any]]] = None,
    dask_options: Optional[dict] = None,
) -> List[Any]:
    """
    Execute `func` over `args_list` in parallel, using either multiprocessing or Dask+SLURM.

    Parameters
    ----------
    func : callable
        Top-level function to execute per task. Must be picklable on workers.
    args_list : iterable of tuples OR single-arg items
        Each element becomes `func(*args)` if it's a tuple, otherwise `func(arg)`.
    num_workers : int
        Degree of parallelism (processes or Dask workers).
    backend : {"mp", "dask"}
        Execution backend.
    postprocess : None | "detach_clone_cpu" | callable
        Postprocess each result before returning (e.g., move torch tensors to CPU).
    dask_options : dict
        Options passed to the Dask SLURM cluster, e.g.:
          dict(
            queue="cpu", cores=4, memory="8GB", walltime="01:00:00",
            job_extra_directives=["--account=..."],
            env_extra=["source ~/.bashrc", "conda activate myenv"],
            adapt=False,  # if True, adapt to len(args_list)
          )

    Returns
    -------
    List of results in the same order as `args_list`.
    """
    pp = _resolve_postprocess(postprocess)
    normalized = _normalize_args_list(args_list)

    if dask_options is None:
        dask_options = dask_options_default

    if backend.lower() == "mp":
        return _run_mp(func, normalized, num_workers, pp)
    elif backend.lower() == "dask":
        return _run_dask_slurm(func, normalized, num_workers, pp, dask_options or {})
    else:
        raise ValueError(f"Unknown backend: {backend!r}. Use 'mp' or 'dask'.")

# --- Internal helpers --------------------------------------------------------
def _resolve_postprocess(postprocess: Optional[Union[str, Callable]]) -> Callable[[Any], Any]:
    if postprocess is None:
        return lambda x: x
    if isinstance(postprocess, str):
        try:
            return POSTPROCESS_PRESETS[postprocess]
        except KeyError:
            raise ValueError(f"Unknown postprocess preset {postprocess!r}. Available: {list(POSTPROCESS_PRESETS)}")
    if callable(postprocess):
        return postprocess
    raise TypeError("postprocess must be None, a preset name, or a callable")

def _normalize_args_list(args_list: Iterable[Union[Tuple[Any, ...], Any]]) -> List[Tuple[Any, ...]]:
    normalized: List[Tuple[Any, ...]] = []
    for item in args_list:
        if isinstance(item, tuple):
            normalized.append(item)
        else:
            normalized.append((item,))
    return normalized

# --- Multiprocessing backend -------------------------------------------------
def _run_mp(
    func: Callable[..., Any],
    normalized_args: Sequence[Tuple[Any, ...]],
    num_workers: int,
    postprocess: Callable[[Any], Any],
) -> List[Any]:
    """
    Local spawn-based multiprocessing using torch.multiprocessing for PyTorch safety.
    NOTE: the *caller* should be under `if __name__ == "__main__":` when running as a script.
    """
    import torch.multiprocessing as mp  # torch-safe multiprocessing

    mp.set_start_method("spawn", force=True)

    job_queue: "mp.Queue" = mp.Queue()
    result_queue: "mp.Queue" = mp.Queue()

    # Fill jobs with positional index so we can re-order results
    for idx, args in enumerate(normalized_args):
        job_queue.put((idx, args))

    # Sentinel to tell workers to exit
    for _ in range(num_workers):
        job_queue.put(None)



    processes: List["mp.Process"] = []
    for _ in range(min(num_workers, max(1, len(normalized_args)))):
        p = mp.Process(target=_worker_loop, args=(func, job_queue, result_queue), daemon=False)
        p.start()
        processes.append(p)

    results: List[Optional[Any]] = [None] * len(normalized_args)
    errors: List[Tuple[int, str]] = []

    remaining = len(normalized_args)
    while remaining:
        idx, out, err = result_queue.get()
        if err is not None:
            errors.append((idx, err))
            results[idx] = RuntimeError(f"Task {idx} failed: {err}")
        else:
            results[idx] = postprocess(out)
        remaining -= 1

    for p in processes:
        p.join()

    if errors:
        # Raise a single aggregated error for visibility (results still returned where possible)
        msgs = "; ".join([f"[{i}] {e}" for i, e in errors[:5]])
        raise RuntimeError(f"{len(errors)} task(s) failed in mp backend. Sample: {msgs}")

    # type: ignore[return-value]
    return results  # type: ignore

def _worker_loop(func, _job_q, _res_q):
    import torch
    torch.set_num_threads(1)  # avoid oversubscription
    while True:
        item = _job_q.get()
        if item is None:
            break
        idx, args = item
        try:
            with _maybe_no_grad():
                out = func(*args)
            _res_q.put((idx, out, None))
        except Exception as e:
            _res_q.put((idx, None, repr(e)))

from contextlib import contextmanager

@contextmanager
def _maybe_no_grad():
    """
    Use torch.no_grad() if torch is installed; otherwise a no-op.
    """
    try:
        import torch
        with torch.no_grad():
            yield
    except Exception:
        # torch not available; proceed without no_grad
        yield

# --- Dask + SLURM backend ----------------------------------------------------
# Wrap func to include optional torch.no_grad and postprocess on workers
def _wrapper(func, postprocess, *args):
    import torch
    torch.set_num_threads(1)
    with _maybe_no_grad():
        return postprocess(func(*args))

def _run_dask_slurm(
    func: Callable[..., Any],
    normalized_args: Sequence[Tuple[Any, ...]],
    num_workers: int,
    postprocess: Callable[[Any], Any],
    dask_options: dict,
) -> List[Any]:
    """
    Use a SLURM-backed Dask cluster to map tasks.
    Requires: `pip install dask distributed dask-jobqueue`
    """
    try:
        from dask.distributed import Client, wait, as_completed
        from dask_jobqueue import SLURMCluster
    except Exception as e:
        raise RuntimeError("Dask + dask-jobqueue are required for backend='dask'. "
                           "Install with: pip install dask distributed dask-jobqueue") from e

    # Default options with sensible fallbacks
    queue = dask_options.get("queue") or dask_options.get("partition") or "cpu"
    cores = int(dask_options.get("cores", 4))
    job_cpu = int(dask_options.get("job_cpu", 4))
    memory = dask_options.get("memory", "8GB")
    walltime = dask_options.get("walltime", "24:00:00")
    processes = int(dask_options.get("processes", 1))
    job_extra_directives = dask_options.get("job_extra_directives", None)
    worker_extra_args = dask_options.get("worker_extra_args", None)

    job_script_prologue = dask_options.get("job_script_prologue", None)
    local_directory = dask_options.get("local_directory", None)

    log_directory = dask_options.get("log_directory", None)
    scheduler_options = dask_options.get("scheduler_options", None)
    adapt = bool(dask_options.get("adapt", False))
    adapt_min = int(dask_options.get("adapt_min", 1))
    adapt_max = int(dask_options.get("adapt_max", max(1, num_workers)))

    cluster = SLURMCluster(
        queue=queue,
        cores=cores,
        memory=memory,
        processes=processes,
        #job_cpu=job_cpu,
        walltime=walltime,
        job_extra_directives=job_extra_directives,
        job_script_prologue=job_script_prologue,
        worker_extra_args=worker_extra_args,
        local_directory=local_directory,
        log_directory=log_directory,
        scheduler_options=scheduler_options,
        death_timeout="60"
    )

    if adapt:
        cluster.adapt(minimum=adapt_min, maximum=adapt_max)
    else:
        # Scale to requested workers; each worker has `cores` threads by default.
        cluster.scale(jobs=num_workers)

    client = Client(cluster)

    # Submit tasks
    futures = [client.submit(_wrapper, func, postprocess, *args, pure=False) for args in normalized_args]

    # Gather in submission order (preserve order using as_completed with placement)
    results: List[Optional[Any]] = [None] * len(futures)
    errors: List[Tuple[int, str]] = []

    # Map futures back to index
    fut_to_idx = {f: i for i, f in enumerate(futures)}
    for f in as_completed(futures):
        idx = fut_to_idx[f]
        try:
            results[idx] = f.result()
        except Exception as e:
            errors.append((idx, repr(e)))
            results[idx] = RuntimeError(f"Task {idx} failed: {e!r}")

    client.close()
    cluster.close()

    if errors:
        msgs = "; ".join([f"[{i}] {e}" for i, e in errors[:5]])
        raise RuntimeError(f"{len(errors)} task(s) failed in dask backend. Sample: {msgs}")

    # type: ignore[return-value]
    return results  # type: ignore
