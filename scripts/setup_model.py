"""Install the merged Qwen model for the code-only distribution."""

from pathlib import Path
import hashlib, subprocess, shutil, sys
import numpy as np
from live import MODEL, DIGEST, verify

URL = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q8_0.gguf"
BASE = "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4"
SIZE = 9527502048


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(source=None):
    if MODEL.is_file():
        verify()
        return
    tmp = MODEL.with_suffix(".gguf.part")
    if tmp.is_symlink():
        raise ValueError("Unexpected symbolic link")
    free = shutil.disk_usage(MODEL.parent).free
    if source and tmp.exists():
        raise FileExistsError(
            f"Move the interrupted download {tmp} before using a local checkpoint."
        )
    if free < max(0, SIZE - (tmp.stat().st_size if tmp.exists() else 0)):
        raise OSError(
            "Insufficient space for the 9.53 GB model. Free up disk space and rerun setup."
        )
    if source:
        with Path(source).open("rb") as src, tmp.open("xb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
    elif not tmp.exists() or tmp.stat().st_size < SIZE:
        if not shutil.which("curl"):
            raise RuntimeError(
                "Install curl or pass the path to the original checkpoint."
            )
        print(
            "Downloading 9.53 GB from Hugging Face. Rerun to resume.",
            file=sys.stderr,
            flush=True,
        )
        subprocess.run(
            [
                "curl",
                "-q",
                "-fL",
                "--progress-bar",
                "--proto",
                "=https",
                "--retry",
                "4",
                "-C",
                "-",
                "-o",
                str(tmp),
                URL,
            ],
            check=True,
        )
    print(
        "Checking checkpoint and applying the trained output rows …",
        file=sys.stderr,
        flush=True,
    )
    original = digest(tmp)
    if original == BASE:
        raw = np.load(MODEL.parent.parent / "agent/core/adapter.npz")["raw"].tobytes()
        if len(raw) != 30464:
            raise ValueError("Invalid adapter")
        with tmp.open("r+b") as f:
            f.seek(11107552)
            f.write(raw)
    if digest(tmp) != DIGEST:
        raise ValueError(f"Wrong model checksum. Check or move {tmp} before retrying.")
    if MODEL.exists():
        raise FileExistsError(MODEL)
    tmp.rename(MODEL)
    print("Verified trained Qwen checkpoint.", file=sys.stderr)


if __name__ == "__main__":
    install(*sys.argv[1:])
