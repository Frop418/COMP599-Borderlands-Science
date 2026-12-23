"""In-process client for a temporary local llama.cpp server, Qwen3.5-9B Q8_0."""

import atexit, json, os, secrets, socket, subprocess, time
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import URLError

from pathlib import Path
import platform, shutil, hashlib, sys

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model/BLS-Qwen3.5-9B-Q8_0.gguf"
DIGEST = "480015a6392fa264efe1489cbe12a6415d57c3be38475941d6ef1d42916a1353"


def verify():
    with MODEL.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Checkpoint SHA-256 mismatch. Move the damaged GGUF out of model/ and rerun setup.")
    print("Verified trained GGUF", DIGEST, file=sys.stderr)


def resolve_server():
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    local = next((ROOT / ".bls-local").glob("llama-b13559-*/**/" + exe), None)
    SERVER = os.getenv("BLS_SERVER") or local or (
        ROOT / "runtime/llama-server"
        if platform.system() == "Darwin" and platform.machine() == "arm64"
        else shutil.which("llama-server")
    )
    if not SERVER or not Path(SERVER).is_file():
        raise FileNotFoundError(
            "Set BLS_SERVER to the absolute path of llama-server (see README)"
        )
    if not os.access(SERVER, os.X_OK):
        raise PermissionError(
            f"Runtime is not executable: {SERVER}. Check the README runtime instructions."
        )
    return SERVER


class Q8:
    def __init__(self):
        SERVER = resolve_server()
        if not MODEL.is_file():
            raise FileNotFoundError(MODEL)
        print("Live trained Qwen 9B:", MODEL, file=sys.stderr, flush=True)
        self.proc = None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.key = secrets.token_hex(24)
        self.http = build_opener(ProxyHandler({}))
        self.calls = 0
        self.tokens = {}
        self.log = ROOT / "inference.log"
        args = [
            str(SERVER),
            "-m",
            str(MODEL),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-webui",
            "--parallel",
            "1",
            "-c",
            "2048",
            "-t",
            "6",
            "--no-warmup",
        ]
        if os.environ.get("BLS_Q8_CPU", "1") == "1":
            args += ["--device", "none", "-ngl", "0"]

        with self.log.open("w") as log:
            self.proc = subprocess.Popen(
                args,
                stdout=log,
                stderr=log,
                env={**os.environ, "LLAMA_API_KEY": self.key},
            )
        atexit.register(self.close)
        until = time.monotonic() + 180
        try:
            while self.proc.poll() is None and time.monotonic() < until:
                try:
                    if self._request("/health", None, 2).get("status") == "ok":
                        return
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.25)
            raise RuntimeError("Local server failed to start. Check " + str(self.log))
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        atexit.unregister(self.close)

    def _request(self, path, data, timeout=120):
        body = None if data is None else json.dumps(data).encode()
        req = Request(
            self.url + path,
            body,
            {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
        )
        with self.http.open(req, timeout=timeout) as r:
            return json.load(r)

    def __call__(self, k):
        self.calls += 1
        letters = "ABCDEFG"
        data = dict(
            prompt="BLS " + k + " ->",
            logit_bias=[[i, 80.0] for i in range(32, 39)],
            grammar="root ::= [ABCDEFG]",
            temperature=1.0,
            samplers=["temperature"],
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            n_predict=1,
            n_probs=32,
            post_sampling_probs=True,
            cache_prompt=False,
            seed=599,
        )
        response = self._request("/completion", data)

        rows = response["completion_probabilities"][0]["top_probs"]
        mapping = {v["token"]: v["prob"] for v in rows if v["token"] in set(letters)}
        if set(mapping) != set(letters):
            raise ValueError("Incomplete candidate probabilities: " + str(mapping))
        import numpy as np

        p = np.array([mapping[k] for k in letters], float)
        if not np.isfinite(p).all() or p.min() < 0 or abs(p.sum() - 1) > 0.001:
            raise ValueError("Invalid candidate probabilities")
        return p / p.sum()
