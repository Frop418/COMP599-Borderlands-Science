"""Install the verified trained Qwen model from GitHub Releases."""

from pathlib import Path
import hashlib, subprocess, shutil, sys
from live import MODEL, DIGEST, verify

URL = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q8_0.gguf"
BASE = "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4"
SIZE = 9527502048


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


RELEASE = "https://github.com/Frop418/COMP599-Borderlands-Science/releases/download/trained-q8-v1"


def install_release():
    """Resume at the last complete part and verify the merged model before use."""
    folder = MODEL.parent
    manifest = (folder / "SHA256SUMS.txt").read_text().splitlines()
    tmp = MODEL.with_suffix(".gguf.assembling")
    if tmp.is_symlink():
        raise ValueError("Unexpected symbolic link")
    part_size = 1_920_000_000
    if shutil.disk_usage(folder).free + (tmp.stat().st_size if tmp.exists() else 0) < SIZE:
        raise OSError("Free at least 12 GB for the model and temporary downloads.")
    with tmp.open("a+b") as out:
        for i in range(5):
            expected, name = manifest[i].split()
            if name != f"{MODEL.name}.{i+1:03d}":
                raise ValueError("Unexpected model manifest")
            start = i * part_size
            length = min(part_size, SIZE - start)
            out.seek(start)
            if out.read(1):
                out.seek(start)
                h = hashlib.sha256()
                remaining = length
                while remaining:
                    block = out.read(min(remaining, 8 << 20))
                    if not block:
                        break
                    h.update(block)
                    remaining -= len(block)
                if remaining == 0 and h.hexdigest() == expected:
                    continue
                out.truncate(start)
            part = folder / name
            cached = folder / (name + ".part")
            if part.is_symlink() or cached.is_symlink():
                raise ValueError("Unexpected symbolic link")
            manual = part.is_file()
            if not manual:
                part = cached
                if not part.exists() or part.stat().st_size < length:
                    print(f"Downloading trained Qwen from GitHub, part {i+1}/5", file=sys.stderr, flush=True)
                    subprocess.run(["curl", "-q", "-fL", "--proto", "=https", "--retry", "4",
                                    "--progress-bar", "-C", "-", "-o", str(part), f"{RELEASE}/{name}"], check=True)
            print(f"Checking part {i+1}/5 ...", flush=True)
            if part.stat().st_size != length or digest(part) != expected:
                raise ValueError(f"Invalid checkpoint part. Move {part} aside and retry.")
            with part.open("rb") as src:
                shutil.copyfileobj(src, out, 4 << 20)
            out.flush()
            if not manual:
                cached.unlink()
        out.truncate(SIZE)
    print("Verifying the complete 9.53 GB model ...", flush=True)
    if digest(tmp) != DIGEST:
        raise ValueError("Merged checkpoint checksum mismatch")
    tmp.rename(MODEL)
    print("Verified trained Qwen checkpoint.", file=sys.stderr)


def install(source=None):
    if MODEL.is_file():
        verify()
        return
    if source is None and not MODEL.with_suffix(".gguf.part").exists():
        return install_release()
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
        import numpy as np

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
