"""Prepare the local runtime, verify Qwen and register a notebook kernel."""
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from live import ROOT, Q8, resolve_server
from setup_model import digest, install

BUILDS = {
    ("Windows", "x86_64"): ("win-cpu-x64.zip", "12006875947be52fd210d0b764162e86838ad7624d6e837f9978f5da8a8c8344"),
    ("Linux", "x86_64"): ("ubuntu-x64.tar.gz", "d631ae492143ce7c059d2625c33a729a91aa22a75b2c14392dee2ccea6b79ecb"),
    ("Linux", "arm64"): ("ubuntu-arm64.tar.gz", "26f4b72cd67496696aa20777aa7920829bc33f42b44e5841a2d013d00f2e9500"),
}


def prepare_runtime():
    system = platform.system()
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(
        platform.machine().lower(), platform.machine().lower())
    if os.getenv("BLS_SERVER"):
        return resolve_server()
    if (system, arch) == ("Darwin", "arm64"):
        server = ROOT / "runtime/llama-server"
        if not os.access(server, os.X_OK):
            server.chmod(server.stat().st_mode | 0o100)
        return resolve_server()
    build = BUILDS.get((system, arch))
    if not build:
        return resolve_server()
    suffix, expected = build
    folder = ROOT / ".bls-local" / ("llama-b13559-" + suffix.split(".")[0])
    if not folder.exists():
        url = "https://github.com/ggml-org/llama.cpp/releases/download/b13559/llama-b13559-bin-" + suffix
        folder.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            archive = Path(tmp) / suffix
            subprocess.run(["curl", "-q", "-fL", "--retry", "3", "--proto", "=https",
                            "-o", str(archive), url], check=True)
            if digest(archive) != expected:
                raise ValueError("Runtime checksum failed")
            target = Path(tmp) / "unpacked"
            if suffix.endswith(".zip"):
                with zipfile.ZipFile(archive) as z:
                    z.extractall(target)
            else:
                with tarfile.open(archive) as t:
                    t.extractall(target, filter="data")
            target.rename(folder)
    return resolve_server()


def main():
    print("3/4  Preparing the runtime and verifying the 9.53 GB model...")
    print("Runtime:", prepare_runtime())
    install()
    print("4/4  Testing live inference and registering the notebook kernel...")
    import numba, matplotlib, jupyterlab, ipykernel
    from ipykernel.kernelspec import install as register
    server = Q8()
    try:
        server("7S2")
    finally:
        server.close()
    print("Live Qwen inference passed.")
    try:
        register(user=True, kernel_name="comp599-bls", display_name="COMP599 (Python 3.12)")
    except PermissionError:
        register(prefix=sys.prefix, kernel_name="comp599-bls", display_name="COMP599 (Python 3.12)")
        print("User kernel directory is read-only. Select the project .venv if prompted.")
    print("SETUP COMPLETE. Open either notebook in notebooks/ and choose Run All.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Setup failed. {exc}")
