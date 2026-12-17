"""
simulation/run_details.py

Record the details of a run (computer, Python, packages, settings) and save
them, so a result can always be traced back to how it was produced.

Writes two files into the given folder:
    run_details.json   machine-readable
    run_details.txt    readable text for the thesis appendix

Called by main.py for every scenario (saved next to experiment_config.json).
It can also be run on its own:
    python -m simulation.run_details [output_folder]

WHERE TO SAVE IT
----------------
    project_root/simulation/run_details.py

PURPOSE
-------
Records how a result was produced: the computer, Python version, package
versions (numpy, scikit-learn, econml ...), tuning settings and the experiment
settings. This lets any result be traced back and repeated, and it gives the
thesis appendix its software table.

HOW IT CONNECTS TO THE OTHER SCRIPTS
------------------------------------
  Called by  main.py (record_run_details) once per scenario; it saves the files
             next to experiment_config.json in that scenario's config folder.
  Reads      simulation/tuning.py and simulation/run_monte_carlo.py (only their
             settings, through import) to record the tuning grid.
  Also run alone:  python -m simulation.run_details [output_folder]

WHAT THIS CODE DOES NOT DO
--------------------------
  * It does not change any setting or run anything.
  * RAM is read on Windows only (it shows nothing on other systems).
  * main.py calls it inside a try/except, so a problem here is logged and does not
    stop the run (but the details are then not saved). Keep the file in place.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

PACKAGES = [
    "numpy", "pandas", "scipy", "scikit-learn", "statsmodels",
    "econml", "joblib", "matplotlib", "openpyxl",
]


def _ram_gb():
    """Installed memory in GB (Windows; None if it cannot be found)."""
    try:
        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong),
                ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong),
                ("ext", ctypes.c_ulonglong),
            ]
        status = Status()
        status.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return round(status.total / 1024 ** 3, 1)
    except Exception:
        return None


def _package_versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "NOT INSTALLED"
    return versions


def _tuning_details():
    """Tuning settings, read from simulation/tuning.py and run_monte_carlo.py."""
    details = {}
    try:
        from simulation import tuning
        details["grid"] = tuning.DEFAULT_GRID
        details["cv_folds"] = tuning.CV_FOLDS
        details["fixed_values_if_off"] = tuning.FIXED_PARAMS
    except Exception as error:
        details["error"] = str(error)
    try:
        from simulation import run_monte_carlo as runner
        details["tuning_on"] = runner.TUNE_HYPERPARAMETERS
    except Exception:
        pass
    return details


def collect_details(config: dict | None = None) -> dict:
    """Gather all details in one dictionary."""
    return {
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "computer": {
            "name": platform.node(),
            "system": f"{platform.system()} {platform.release()}",
            "version": platform.version(),
            "processor": platform.processor(),
            "cpu_cores": os.cpu_count(),
            "ram_gb": _ram_gb(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "virtual_environment": sys.prefix != getattr(
                sys, "base_prefix", sys.prefix),
        },
        "packages": _package_versions(),
        "tuning": _tuning_details(),
        "experiment_settings": config or {},
    }


def _as_text(details: dict) -> str:
    lines = ["RUN DETAILS", "=" * 60,
             f"Recorded at : {details['recorded_at']}", ""]

    computer = details["computer"]
    lines += ["Computer", "-" * 60]
    for key in ("name", "system", "version", "processor", "cpu_cores",
                "ram_gb"):
        lines.append(f"  {key:12s}: {computer[key]}")

    python = details["python"]
    lines += ["", "Python", "-" * 60]
    for key, value in python.items():
        lines.append(f"  {key:22s}: {value}")

    lines += ["", "Packages", "-" * 60]
    for name, version in details["packages"].items():
        lines.append(f"  {name:14s}: {version}")

    lines += ["", "Hyperparameter tuning", "-" * 60]
    for key, value in details["tuning"].items():
        lines.append(f"  {key}: {value}")

    if details["experiment_settings"]:
        lines += ["", "Experiment settings", "-" * 60]
        for key, value in details["experiment_settings"].items():
            lines.append(f"  {key}: {value}")

    return "\n".join(lines) + "\n"


def record_run_details(folder, config: dict | None = None) -> Path:
    """Save run_details.json and run_details.txt in `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    details = collect_details(config)

    (folder / "run_details.json").write_text(
        json.dumps(details, indent=2, default=str), encoding="utf-8")
    text_path = folder / "run_details.txt"
    text_path.write_text(_as_text(details), encoding="utf-8")
    return text_path


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    path = record_run_details(target)
    print(path.read_text(encoding="utf-8"))
    print(f"Saved in: {path.parent}")
