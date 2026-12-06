"""00_setup_check.py - is the Mac ready? Also fetches the official NIH metadata CSV and split lists.

Run:  python 00_setup_check.py
Writes: setup_report.txt (paste it to Claude)
"""
import importlib
import platform
import shutil
import sys

from common import HERE, Report, get_meta_files

r = Report("setup_report.txt")
r.say("=== Machine ===")
r.say("python:", sys.version.split()[0], "| chip:", platform.machine(), "| macOS:", platform.mac_ver()[0] or "n/a")
r.say(f"free disk: {shutil.disk_usage(HERE).free / 1e9:.0f} GB")

r.say("\n=== Packages ===")
for pkg in ["datasets", "pandas", "numpy", "PIL", "torch", "torchxrayvision", "huggingface_hub"]:
    try:
        mod = importlib.import_module(pkg)
        r.say(f"  {pkg:<16} OK  {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        r.say(f"  {pkg:<16} MISSING  ({type(e).__name__}: {e})")
try:
    import torch
    r.say("Apple GPU (MPS) available:", torch.backends.mps.is_available())
except Exception:  # noqa: BLE001
    pass

r.say("\n=== NIH metadata CSV + official split lists ===")
for line in get_meta_files():
    r.say(line)
r.save()
