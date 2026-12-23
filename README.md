# Borderlands Science player simulator

Alexandre Morin · McGill University · COMP 599

Run the trained agent on a puzzle, replay its moves and compare them with a recorded human game on the same board. The agent makes its own decisions using the board, difficulty and seed. Human moves are used only for playback.

| Notebook | Purpose | Default mode |
|---|---|---|
| [COMP599_Replay.ipynb](COMP599_Replay.ipynb) | Watch one agent game alongside a recorded human game | Live Qwen |
| [COMP599_Statistics.ipynb](COMP599_Statistics.ipynb) | Generate 582 simulations and reproduce the paper’s tables, confidence intervals and plots | Cached Qwen |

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
| **Live Qwen** | Python 3.12, curl, llama-server and about 12 GB free after extraction. 16 GB RAM or more recommended. | The first run downloads the pinned 9.53 GB Q8 base checkpoint, applies the trained update and verifies the SHA-256. The agent calls Qwen locally before first reaching par. |
| **Cached Qwen** | Set `LIVE = False` in the second code cell before running it. | Uses the 225 archived probability vectors. No server or model download is required. |

GitHub includes the trained adapter. The first live setup requires internet access to fetch the base model from Hugging Face. If you already have the original checkpoint listed in [model/NOTICE](model/NOTICE), run `python setup_model.py "/path/to/Qwen3.5-9B-Q8_0.gguf"` after running `python -m pip install -r requirements.txt`. This creates a verified, trained copy in `model/` and leaves the original untouched. No API key, GPU or external game client is required. See [model provenance](model/NOTICE).

### Live runtime

Set this up **before starting JupyterLab**. Skip this step for cached mode.

- **Apple Silicon Mac** — The repository includes llama.cpp b13559. Use native arm64 Python. Check with `python3.12 -c "import platform; print(platform.machine())"`.
- **Linux or Intel Mac** — Extract the matching [llama.cpp b13559 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13559) and run `export BLS_SERVER="/absolute/path/to/llama-server"` with the actual executable path.
- **Windows PowerShell** — Extract the Windows runtime and set `$env:BLS_SERVER = "C:\path\to\llama-server.exe"` with the actual path.

Keep the executable with its runtime libraries. On Linux and Windows you can also put its directory on PATH. If your system blocks the bundled executable, use a trusted local build via BLS_SERVER.

## 2. Run either notebook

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

The launcher opens the replay notebook by default. Open the other notebook in the JupyterLab file browser, or launch it directly with `python start_notebook.py --statistics` (Windows PowerShell uses `.\.venv\Scripts\python.exe start_notebook.py --statistics`). Run one live session at a time.

### Replay a game

Select **Run → Run All Cells** to run the live example. The first cell installs NumPy if needed. The second launches the agent after model setup. The next three display the agent, human and side-by-side replays. A first download can take several minutes. If it stops, rerun the second cell to resume.

**Expected result on the tested Apple Silicon Mac** — With `SEED = 599` and `LIVE = True`, look for **Puzzle 175 of 194**, **Level 7**, **Live Qwen calls 6**, **7 agent edits** and **14 human edits**. The agent receives a short context code and combines Qwen probabilities with the move policy before the first par crossing. The recorded human moves are loaded separately for playback.

Press **Play** or step through the boards with the slider. The comparison aligns edit numbers, so the shorter game holds its final board. The transcript and three HTML files are saved in a new `outputs/seed-599-…/` directory. Open those files directly in a browser if a viewer blocks the embedded players.

To try another pair, change `SEED` to any nonnegative integer and rerun from the second code cell. The seed selects one of 194 puzzles and controls agent sampling. Each puzzle has one verified human recording. Different seeds can select the same puzzle.

### Reproduce the statistical results

Open [COMP599_Statistics.ipynb](COMP599_Statistics.ipynb) and choose **Run → Run All Cells**. The saved preview shows the default run. Each execution generates new games, five CSV files and two PNG figures. Allow a few minutes.

- Keep `RUN_ID = 0` and `LIVE = False` for the paper’s seed schedule and cached probabilities.
- Change `RUN_ID` to another nonnegative integer for a new set of simulations on the same puzzles. Rerun from the settings cell onward.
- Set `LIVE = True` to use live inference. The notebook installs the model if needed.

## 3. Play a single board from the terminal

These commands are independent of the notebook. Open a terminal in the repository root. Activate the environment above with `source .venv/bin/activate` or `.\.venv\Scripts\Activate.ps1`. If needed, create it first with the first command for your platform. If PowerShell blocks activation, replace `python` below with `.\.venv\Scripts\python.exe`.

Install the gameplay dependency, prepare the live checkpoint and play the built-in [level 6 puzzle](agent/core/demo.json).

```sh
python -m pip install -r requirements.txt
python setup_model.py
python play.py --seed 599 --watch
```

For cached play, skip the model setup and run `python play.py --cached --seed 599 --watch`. The terminal uses a fixed starting board. The replay notebook also uses the seed to select a board, so the same seed can produce a different game.

To play a new puzzle, copy `agent/core/demo.json` to `puzzle.json` and edit its columns, guides, level (6–8), par and gap budget. Columns and guides run from bottom to top. Start below par with a positive gap budget. To save a transcript, run `python play.py puzzle.json --seed 42 > replay.json`.

## 4. Reproduce the paper’s statistics

Use Python 3.12 in the project folder with the virtual environment activated. This runs the evaluation from Section 2.9. The notebook is optional.

```sh
python -m pip install -r requirements.txt numba==0.60.0
python reproduce.py
```

The default uses the trained Qwen probabilities supplied with the agent, as in the paper. It replays the 194 recorded human games and generates 582 new simulations. No saved agent games or result tables are required. Numba speeds up the move policy and can be omitted.

For live inference, follow the runtime instructions in Section 1, then run these commands.

```sh
python setup_model.py
python reproduce.py --live
```

Live mode queries the trained model once per distinct context and reuses the answer during that run. Different inference builds can produce small numerical differences that change sampled moves.

### Reading the results

Each run prints the results and saves five CSV files in a new `outputs/paper-…/` folder.

| File | Paper location | Contents |
|---|---|---|
| `table2.csv` | Table 2 | Six training rates calculated from aggregate counts for 80,317 games. The original training logs are excluded. |
| `results.csv` | Sections 3.1 and 3.2, Figure 3, Discussion | Means, placement, column transitions, immediate reversals, stopping intervals and the percentage continuing for at least 30 edits after par |
| `distributions.csv` | Figure 2 | Sample sizes, medians, quartiles and 10th and 90th percentiles |
| `postpar.csv` | Section 3.1 and Discussion | Achievement at first reaching par, net gain after par, final achievement and persistence on puzzles with three uncapped runs |
| `summary.csv` | Section 3.1 | Submissions, capped games, complete puzzles and the share of the achievement gap arising after par |

Differences are agent minus human. Rates are percentages and their differences are percentage points. Pointwise 95% intervals use 5,000 paired bootstrap samples with seed 599. Each sampled puzzle retains its human game and all three simulations. Move rates pool eligible transitions.

The study uses the original puzzle order, no personal history and separate seeds for goal sampling and move selection. For zero-based puzzle index `i` and replicate `r` (0, 1 or 2), the seeds are `379100 + i + 10000*r` and `839105 + i + 10000*r`. These formulas apply to run 0. Other runs add `30000 * RUN_ID` to both seeds. Use `python reproduce.py --run-id 1` for the first alternative. The bootstrap seed stays fixed. The replay notebook uses a separate demonstration seed.

The published run had 566 submissions and 16 games at the 120-edit limit. Six games never reached par and contribute only to achievement among the three primary outcomes. The post-par comparison retains 183 puzzles.

## Troubleshooting

- **Missing runtime** — Set `BLS_SERVER` before starting the notebook. On Apple Silicon, restore the executable bit with `chmod +x runtime/llama-server` if your ZIP extractor removed it.
- **Download stopped** — Run the second code cell again or rerun `python setup_model.py` to resume.
- **Server failed to start** — Read `inference.log` in the project folder. Run one live session at a time. Live mode never switches to cached predictions automatically.
- **Replay blocked** — Open the exported HTML files directly in a browser.

See the [model credits and license](model/NOTICE) and [llama.cpp license](runtime/LICENSE).
