"""Launch JupyterLab with writable per-environment state, including on managed machines."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use the Python 3.12 environment described in README.md.")
    if sys.prefix == sys.base_prefix:
        raise SystemExit(
            "Launch with the virtual environment's Python as shown in README.md."
        )
    state = Path(sys.prefix) / ".comp599-jupyter"
    for name, folder in [
        ("JUPYTER_DATA_DIR", "data"),
        ("JUPYTER_RUNTIME_DIR", "runtime"),
        ("JUPYTER_CONFIG_DIR", "config"),
        ("IPYTHONDIR", "ipython"),
    ]:
        path = state / folder
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.environ[name] = str(path)
    # The launcher isolates Jupyter's data directory, so a user-level kernel
    # installed during setup may be invisible. Bind this copy's interpreter.
    from ipykernel.kernelspec import install
    from jupyter_client.kernelspec import KernelSpecManager

    data = Path(os.environ["JUPYTER_DATA_DIR"])
    os.environ["JUPYTER_PATH"] = os.pathsep.join(
        filter(None, (str(data), os.environ.get("JUPYTER_PATH")))
    )
    name = "comp599-bls"
    manager = KernelSpecManager()
    if (name not in manager.find_kernel_specs()
            or manager.get_kernel_spec(name).argv[0] != sys.executable):
        install(user=True, kernel_name=name, display_name="COMP599 (Python 3.12)")
    os.chdir(ROOT)
    from jupyterlab.labapp import main as lab

    notebook = "notebooks/COMP599_Replay.ipynb"
    if "--statistics" in sys.argv:
        sys.argv.remove("--statistics")
        notebook = "notebooks/COMP599_Statistics.ipynb"
    sys.argv[1:1] = [notebook]
    lab()


if __name__ == "__main__":
    main()
