"""Self-describing simulation run storage (Zarr v3 + Parquet catalog).

Directory layout under $SIM_DATA_DIR (defaults to <repo_root>/sim_archive):
    baselines/<run_id>.zarr   Immutable golden reference runs
    runs/<run_id>.zarr        Ephemeral sweep runs (safe to prune)
    catalog.parquet           Append-only index of scalar KPIs & metadata
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import socket
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import pyarrow
import scipy
import zarr

from sim.runner import SimResult


REPO_ROOT = Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Resolve data directory from $SIM_DATA_DIR, falling back to ./sim_archive."""
    env_dir = os.environ.get("SIM_DATA_DIR")
    root = Path(env_dir).expanduser() if env_dir else REPO_ROOT / "sim_archive"
    (root / "baselines").mkdir(parents=True, exist_ok=True)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    return root


def collect_git_sha() -> str:
    """Return short HEAD SHA (with '-dirty' suffix if tracked files are modified)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
        return f"{sha}-dirty" if dirty != 0 else sha
    except Exception:
        return "unknown"


def collect_host_info() -> dict[str, Any]:
    """Capture machine, CPU, GPU, and library versions for hardware-aware benchmarking."""
    cpu = platform.processor() or platform.machine()
    gpu = "none"
    if platform.system() == "Darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if brand:
                cpu = brand
                if "Apple" in brand:
                    gpu = f"{brand} (integrated)"
        except Exception:
            pass

    return {
        "machine": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": cpu,
        "cpu_count": os.cpu_count() or 0,
        "gpu": gpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "zarr": zarr.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
    }


def _to_json_safe(value: Any) -> Any:
    """Convert numpy scalars/arrays into JSON-serializable Python primitives."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    return value


def save_run(
    result: SimResult,
    *,
    run_id: str,
    category: str = "runs",
    scenario: str = "",
    sweep_id: str | None = None,
    inputs: dict[str, Any] | None = None,
    kpis: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
    data_dir: Path | None = None,
) -> Path:
    """Save a self-describing Zarr v3 run archive and append a row to catalog.parquet."""
    if category not in ("baselines", "runs"):
        raise ValueError(f"category must be 'baselines' or 'runs', got {category!r}")

    root_dir = get_data_dir() if data_dir is None else Path(data_dir)
    (root_dir / category).mkdir(parents=True, exist_ok=True)

    rel_path = Path(category) / f"{run_id}.zarr"
    store_path = root_dir / rel_path
    if category == "baselines" and store_path.exists():
        raise FileExistsError(f"Baseline {store_path} already exists (baselines are immutable).")

    timestamp_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    git_sha = collect_git_sha()
    host = collect_host_info()
    scenario_name = scenario or (extra_meta or {}).get("scenario", "")

    # Build Zarr hierarchy matching docs/ARCHITECTURE.md
    store = zarr.open_group(store_path, mode="w")

    meta_group = store.create_group("meta")
    meta_attrs: dict[str, Any] = {
        "run_id": run_id,
        "category": category,
        "scenario": scenario_name,
        "sweep_id": sweep_id or "",
        "timestamp_utc": timestamp_utc,
        "git_sha": git_sha,
        "solver": result.solver,
        "rtol": float(result.rtol),
        "atol": float(result.atol),
        "dt_ctrl": float(result.dt_ctrl),
        "host": host,
    }
    if extra_meta:
        meta_attrs.update(_to_json_safe(extra_meta))
    meta_group.attrs.update(meta_attrs)

    inputs_group = store.create_group("inputs")
    if inputs:
        for key, val in inputs.items():
            if isinstance(val, np.ndarray):
                inputs_group.create_array(key, data=val)
            else:
                inputs_group.attrs[key] = _to_json_safe(val)

    time_group = store.create_group("time")
    time_group.create_array("t", data=result.t)
    time_group.create_array("t_u", data=result.t[:-1])
    time_group.attrs["units"] = "s"

    outputs_group = store.create_group("outputs")
    raw_group = outputs_group.create_group("raw")
    raw_group.create_array("x", data=result.x)
    raw_group.create_array("force_cmd", data=result.force_cmd)
    raw_group.create_array("torque_cmd", data=result.torque_cmd)
    raw_group.create_array("force_act", data=result.force_act)
    raw_group.create_array("torque_act", data=result.torque_act)
    raw_group.create_array("quat_norm_err", data=result.quat_norm_err)

    kpi_attrs: dict[str, Any] = {
        "wall_time_ms": float(result.wall_time_ms),
        "nfev": int(result.nfev_total),
        "njev": int(result.njev_total),
        "nlu": int(result.nlu_total),
        "n_ode_steps": int(result.n_ode_steps_total),
        "max_quat_norm_err": float(np.max(result.quat_norm_err)),
    }
    if kpis:
        kpi_attrs.update(_to_json_safe(kpis))
    outputs_group.create_group("kpis").attrs.update(kpi_attrs)

    # Append summary row to catalog.parquet (storing portable relative path)
    row: dict[str, Any] = {
        "run_id": run_id,
        "category": category,
        "scenario": scenario_name,
        "sweep_id": sweep_id or "",
        "rel_path": rel_path.as_posix(),
        "timestamp_utc": timestamp_utc,
        "git_sha": git_sha,
        "host_machine": host["machine"],
        "host_cpu": host["cpu"],
        "solver": result.solver,
        "rtol": float(result.rtol),
        "atol": float(result.atol),
        "dt_ctrl": float(result.dt_ctrl),
    }
    row.update(kpi_attrs)

    catalog_path = root_dir / "catalog.parquet"
    new_df = pd.DataFrame([row])
    if catalog_path.exists():
        existing_df = pd.read_parquet(catalog_path)
        if "scenario" not in existing_df.columns:
            existing_df["scenario"] = "hover_slew"
        # Replace if re-running same run_id in runs/; otherwise append
        existing_df = existing_df[existing_df["run_id"] != run_id]
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df
    combined_df.to_parquet(catalog_path, index=False)

    return store_path


def load_catalog(data_dir: Path | None = None) -> pd.DataFrame:
    """Load catalog.parquet from $SIM_DATA_DIR (or empty DataFrame if not yet created)."""
    root_dir = get_data_dir() if data_dir is None else Path(data_dir)
    catalog_path = root_dir / "catalog.parquet"
    if not catalog_path.exists():
        return pd.DataFrame()
    return pd.read_parquet(catalog_path)


def load_run(rel_path: str | Path, data_dir: Path | None = None) -> dict[str, Any]:
    """Load metadata, inputs, time vectors, raw trajectories, and KPIs from a Zarr run."""
    root_dir = get_data_dir() if data_dir is None else Path(data_dir)
    store = zarr.open_group(root_dir / rel_path, mode="r")

    inputs_data: dict[str, Any] = dict(store["inputs"].attrs)
    for name in store["inputs"].array_keys():
        inputs_data[name] = np.asarray(store["inputs"][name])

    raw_data = {name: np.asarray(store["outputs"]["raw"][name]) for name in store["outputs"]["raw"].array_keys()}
    time_data = {name: np.asarray(store["time"][name]) for name in store["time"].array_keys()}

    return {
        "meta": dict(store["meta"].attrs),
        "inputs": inputs_data,
        "time": time_data,
        "raw": raw_data,
        "kpis": dict(store["outputs"]["kpis"].attrs),
    }
