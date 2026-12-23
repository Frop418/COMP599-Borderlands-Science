"""First-run model setup, before installing any third-party Python packages."""
import subprocess
import sys

if sys.version_info[:2] != (3, 12):
    sys.exit("Setup requires Python 3.12.")

from live import MODEL, resolve_server
from setup_model import install

print("Preparing trained Qwen 9B. Keep this window open until verification finishes.")
try:
    install()
except (OSError, ValueError, subprocess.CalledProcessError) as exc:
    sys.exit(f"MODEL SETUP FAILED. {exc}\nCheck model/ and your connection. Rerun setup to resume.")
print(f"MODEL VERIFIED - {MODEL.name} ({MODEL.stat().st_size:,} bytes).")
try:
    print("Runtime located:", resolve_server())
except OSError as exc:
    print("Runtime setup still required:", exc)
print("Next, follow the runtime and Python environment instructions in README.md.")
