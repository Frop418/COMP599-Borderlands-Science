# Borderlands Science player simulator

Alexandre Morin · McGill University · COMP 599

Run the trained agent on a puzzle, replay its moves and compare them with a recorded human game on the same board. The agent makes its own decisions using the board, difficulty and seed. Human moves are used only for playback.

## 1. Download the project

Choose **Code → Download ZIP** and extract it, or clone the repository.

```sh
git clone https://github.com/Frop418/COMP599-Borderlands-Science.git
cd COMP599-Borderlands-Science
```

Run all setup commands from the folder containing `COMP599_Replay.ipynb`, `README.md` and `agent/`. Keep these files together. GitHub's notebook preview is static. Run the notebook locally for interactive playback.

### Choose a mode before running the cells

| Mode | Setup | What runs |
|---|---|---|
| **Live Qwen** (default) | Python 3.12, curl, llama-server and about 12 GB free after extraction. 16 GB RAM or more recommended. | The first run downloads the pinned 9.53 GB Q8 base checkpoint, applies the trained update and verifies the SHA-256. The agent calls Qwen locally before first reaching par. |
| **Cached Qwen** | Set `LIVE = False` in the second code cell before running it. | Uses the 225 archived probability vectors. No server or model download is required. |

GitHub includes the trained adapter. The first live setup requires internet access to fetch the base model from Hugging Face. If you already have the original checkpoint listed in [model/NOTICE](model/NOTICE), run `python setup_model.py "/path/to/Qwen3.5-9B-Q8_0.gguf"` after running `python -m pip install -r requirements.txt`. This creates a verified, trained copy in `model/` and leaves the original untouched. No API key, GPU or external game client is required. See [model provenance](model/NOTICE).

### Live runtime

Set this up **before starting JupyterLab**. Skip this step for cached mode.

- **Apple Silicon Mac** — The repository includes llama.cpp b13559. Use native arm64 Python. Check with `python3.12 -c "import platform; print(platform.machine())"`.
- **Linux or Intel Mac** — Extract the matching [llama.cpp b13559 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13559) and run `export BLS_SERVER="/absolute/path/to/llama-server"` with the actual executable path.
- **Windows PowerShell** — Extract the Windows runtime and set `$env:BLS_SERVER = "C:\path\to\llama-server.exe"` with the actual path.

Keep the executable with its runtime libraries. On Linux and Windows you can also put its directory on PATH. If your system blocks the bundled executable, use a trusted local build via BLS_SERVER.

## 2. Run the [notebook](COMP599_Replay.ipynb)

Use 64-bit Python 3.12. Run the commands for your platform once. If JupyterLab is already installed, you can open the notebook directly with a clean Python 3.12 kernel.

**macOS or Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
python start_notebook.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe start_notebook.py
```

The launcher stores Jupyter settings and runtime files inside this virtual environment so it can open notebooks even if your home directory is read-only. To reopen the project, run the last command again with the same environment.

### Play and compare

Select **Run → Run All Cells** to run the live example. The first cell installs NumPy if needed. The second launches the agent after model setup. The next three display the agent, human and side-by-side replays. A first download can take several minutes. If it stops, rerun the second cell to resume.

**Expected result on the tested Apple Silicon Mac** — With `SEED = 599` and `LIVE = True`, look for **Puzzle 175 of 194**, **Level 7**, **Live Qwen calls 6**, **7 agent edits** and **14 human edits**. The agent receives a short context code and combines Qwen probabilities with the move policy before the first par crossing. The recorded human moves are loaded separately for playback.

Press **Play** or step through the boards with the slider. The comparison aligns edit numbers, so the shorter game holds its final board. The transcript and three HTML files are saved in a new `outputs/seed-599-…/` directory. Open those files directly in a browser if a viewer blocks the embedded players.

To try another pair, change `SEED` to any nonnegative integer and rerun from the second code cell. The seed selects one of 194 puzzles and controls agent sampling. Each puzzle has one verified human recording. Different seeds can select the same puzzle.

## 3. Play a single board from the terminal

These commands are independent of the notebook. Open a terminal in the repository root. Activate the environment above with `source .venv/bin/activate` or `.\.venv\Scripts\Activate.ps1`. If needed, create it first with the first command for your platform. If PowerShell blocks activation, replace `python` below with `.\.venv\Scripts\python.exe`.

Install the gameplay dependency, prepare the live checkpoint and play the built-in [level 6 puzzle](agent/core/demo.json).

```sh
python -m pip install -r requirements.txt
python setup_model.py
python play.py --seed 599 --watch
```

For cached play, skip the model setup and run `python play.py --cached --seed 599 --watch`. The terminal uses a fixed starting board. The notebook also uses the seed to select a board, so the same seed can produce a different game.

To play a new puzzle, copy `agent/core/demo.json` to `puzzle.json` and edit its columns, guides, level (6–8), par and gap budget. Columns and guides run from bottom to top. Start below par with a positive gap budget. To save a transcript, run `python play.py puzzle.json --seed 42 > replay.json`.

## Troubleshooting

- **Missing runtime** — Set `BLS_SERVER` before starting the notebook. On Apple Silicon, restore the executable bit with `chmod +x runtime/llama-server` if your ZIP extractor removed it.
- **Download stopped** — Run the second code cell again or rerun `python setup_model.py` to resume.
- **Server failed to start** — Read `inference.log` in the project folder. Run one live session at a time. Live mode never switches to cached predictions automatically.
- **Replay blocked** — Open the exported HTML files directly in a browser.

See the [model credits and license](model/NOTICE) and [llama.cpp license](runtime/LICENSE).
