#!/bin/bash
set -eu
cd "$(dirname "$0")"
trap 'echo "Setup stopped. Check the error above and rerun this file to resume."; if [ -t 0 ]; then read -r -p "Press Return to close..." || true; fi' ERR
echo "1/4  Preparing the private Python environment..."
export UV_CACHE_DIR="$PWD/.bls-local/cache" UV_PYTHON_INSTALL_DIR="$PWD/.bls-local/python" UV_NO_MODIFY_PATH=1
export UV_NATIVE_TLS=true UV_HTTP_TIMEOUT=180
case "$(uname -s)-$(uname -m)" in
 Darwin-arm64) target=aarch64-apple-darwin; hash=dc3bee4abbb3bac267a3985a23ea7617d19d41ff381dbaf560ba415ad65af68f ;;
 Darwin-x86_64) target=x86_64-apple-darwin; hash=f86836c637333c65bbc7902acc9c49888eef9fbd15dccbc1946b10e30b041073 ;;
 Linux-x86_64) target=x86_64-unknown-linux-gnu; hash=c2def3db178ade63933fa15ffc96e882c196ce53e06173dcee05b36c5f6f68f5 ;;
 Linux-aarch64) target=aarch64-unknown-linux-gnu; hash=f8e23ec786b18660ade6b033b6191b7e9c283c872eeb8c4531d56a873decf160 ;;
 *) echo "Unsupported platform"; exit 1 ;;
esac
dir=".bls-local/uv-0.9.18-$target"
uv="$dir/uv"
if [ ! -x "$uv" ]; then
    mkdir -p "$dir"
    curl -q -fLsS --retry 3 --proto '=https' -o "$dir/uv.tar.gz" "https://github.com/astral-sh/uv/releases/download/0.9.18/uv-$target.tar.gz"
    if command -v sha256sum >/dev/null; then
        echo "$hash  $dir/uv.tar.gz" | sha256sum -c -
    else
        echo "$hash  $dir/uv.tar.gz" | shasum -a 256 -c -
    fi
    tar -xzf "$dir/uv.tar.gz" -C "$dir" --strip-components=1 "uv-$target/uv"
fi
if [ ! -f .venv/pyvenv.cfg ]; then
    "$uv" venv --python 3.12 .venv
fi
.venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else "Existing .venv requires Python 3.12. Move it aside before retrying.")'
echo "2/4  Installing notebook and agent dependencies..."
"$uv" pip install --python .venv/bin/python -r requirements-notebook.txt
.venv/bin/python -u scripts/check_model.py
