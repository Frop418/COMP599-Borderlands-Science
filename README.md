# Borderlands Science player simulator

Alexandre Morin · McGill University · COMP 599

> [!IMPORTANT]
> **Required before running either notebook or the agent: run the model setup executable once.**
>
> 1. Extract the [latest project ZIP](https://github.com/Frop418/COMP599-Borderlands-Science/archive/refs/heads/main.zip). Install Python 3.12 and have 12 GB of disk space free.
> 2. In the extracted folder beside this README, double-click **`Setup_Model.command` on Mac** or **`Setup_Model.bat` on Windows**. On Linux, run `bash Setup_Model.command` in the project folder.
> 3. Keep the window open. Setup downloads any missing [model parts](https://github.com/Frop418/COMP599-Borderlands-Science/releases/tag/trained-q8-v1), checks each one and joins all five into the **9.53 GB trained model**. Individual parts cannot run on their own.
> 4. **Wait for `MODEL VERIFIED`** before continuing to the [runtime instructions](#required-model-and-runtime). If setup stops, fix the reported issue and run the same file again.
>
> Already downloaded the five files? Put `.001` through `.005` in `model/` with their original names **before** running setup. Allow 22 GB total for the parts and merged file.

Run the trained agent on a puzzle, replay its moves and compare them with a recorded human game on the same board. The agent makes its own decisions using the board, difficulty and seed. Human moves are used only for playback.

| Notebook | Purpose |
|---|---|
| [COMP599_Replay.ipynb](notebooks/COMP599_Replay.ipynb) | Watch one agent game alongside a recorded human game |
| [COMP599_Statistics.ipynb](notebooks/COMP599_Statistics.ipynb) | Generate 582 simulations and reproduce the paper’s tables, confidence intervals and plots |

## Repository layout

| Folder | What’s inside |
|---|---|
| [notebooks/](notebooks/) | Start with Replay for one game or Statistics for the full study. |
| [data/](data/) | The 194 study puzzles, human scores and recorded edits. |
| [agent/](agent/) | Board rules, decision policy, trained parameters and Qwen adapter. |
| [scripts/](scripts/) | Notebook launcher, model setup, live inference, replay viewer and statistical analysis. |
| [model/](model/) | Model license and provenance. Setup installs the trained checkpoint here. |
| [runtime/](runtime/) | Bundled Apple Silicon inference server and libraries. |

Runs create a local `outputs/` folder for replays, tables and figures.

## 1. Download the project and run setup

Choose **Code → Download ZIP** and extract it, or clone the repository.

```sh
git clone https://github.com/Frop418/COMP599-Borderlands-Science.git
cd COMP599-Borderlands-Science
```

Run the setup executable above once after extracting or cloning. If double-clicking is unavailable, run `bash Setup_Model.command` on Mac or Linux, or `.\Setup_Model.bat` in Windows PowerShell. Windows requires the Python launcher (`py -3.12`) or a Python 3.12 virtual environment in `.venv`.

Run all setup commands from the repository root, where `README.md` and `requirements.txt` are located. GitHub's notebook preview is static. Run the notebook locally for interactive playback.

### Required model and runtime

Both notebooks and both terminal commands run **live Qwen3.5-9B Q8_0** locally. Use 64-bit Python 3.12, curl, llama-server and at least 12 GB of free disk space after extraction. We recommend 16 GB of RAM or more.

The trained checkpoint already includes the adapter. Setup verifies each part and the complete file by SHA-256. Later runs reuse the installed model. Every eligible pre-par decision queries it anew, even when the context repeats. The model is inactive after the first par crossing. No external API key is needed. See [model provenance](model/NOTICE).

Set up the runtime **before starting JupyterLab**.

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
python scripts/start_notebook.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe scripts/start_notebook.py
```

The launcher stores Jupyter settings and runtime files inside this virtual environment so it can open notebooks even if your home directory is read-only. To reopen the project, run the last command again with the same environment.

The launcher opens the replay notebook by default. Open the other notebook in the JupyterLab file browser, or launch it directly with `python scripts/start_notebook.py --statistics` (Windows PowerShell uses `.\.venv\Scripts\python.exe scripts/start_notebook.py --statistics`). Run one live session at a time.

### Replay a game

Select **Run → Run All Cells** to run the live example. The first cell installs NumPy if needed. The second launches the agent after model setup. The next three display the agent, human and side-by-side replays.

**Expected result on the tested Apple Silicon Mac** — With `SEED = 599`, look for **Puzzle 175 of 194**, **Level 7**, **Live Qwen calls 6**, **7 agent edits** and **14 human edits**. The agent receives a short context code and combines Qwen probabilities with the move policy before the first par crossing. The recorded human moves are loaded separately for playback.

Press **Play** or step through the boards with the slider. The comparison aligns edit numbers, so the shorter game holds its final board. The transcript and three HTML files are saved in a new `outputs/seed-599-…/` directory. Open those files directly in a browser if a viewer blocks the embedded players.

To try another pair, change `SEED` to any nonnegative integer and rerun from the second code cell. The seed selects one of 194 puzzles and controls agent sampling. Each puzzle has one verified human recording. Different seeds can select the same puzzle.

### Reproduce the statistical results

Open [COMP599_Statistics.ipynb](notebooks/COMP599_Statistics.ipynb) and choose **Run → Run All Cells**. Each execution generates new games, five CSV files and two PNG figures. The full study makes thousands of local model calls. Allow at least 30 minutes and potentially several hours on CPU. Keep the computer awake and run one notebook at a time.

- Keep `RUN_ID = 0` for the paper’s seed schedule.
- Change `RUN_ID` to another nonnegative integer for a new set of simulations on the same puzzles. Rerun from the settings cell onward.

## 3. Play a single board from the terminal

These commands are independent of the notebook. Open a terminal in the repository root. Activate the environment above with `source .venv/bin/activate` or `.\.venv\Scripts\Activate.ps1`. If needed, create it first with the first command for your platform. If PowerShell blocks activation, replace `python` below with `.\.venv\Scripts\python.exe`.

Install the gameplay dependency, then play the built-in [level 6 puzzle](agent/core/demo.json).

```sh
python -m pip install -r requirements.txt
python scripts/play.py --seed 599 --watch
```

The terminal uses a fixed starting board. The replay notebook also uses the seed to select a board, so the same seed can produce a different game.

To play a new puzzle, copy `agent/core/demo.json` to `puzzle.json` and edit its columns, guides, level (6–8), par and gap budget. Columns and guides run from bottom to top. Start below par with a positive gap budget. To save a transcript, run `python scripts/play.py puzzle.json --seed 42 > replay.json`.

## 4. Reproduce the paper’s statistics

Use Python 3.12 in the project folder with the virtual environment activated. This runs the evaluation from Section 2.9. The notebook is optional.

```sh
python -m pip install -r requirements.txt numba==0.60.0
python scripts/reproduce.py
```

The command replays 194 recorded human games and generates 582 new simulations. It reports the number of live Qwen calls. Inference uses seed 599. Small numerical differences between runtime builds or processors can change sampled moves. Numba accelerates the move policy.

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

The study uses the original puzzle order, no personal history and separate seeds for goal sampling and move selection. For zero-based puzzle index `i` and replicate `r` (0, 1 or 2), the seeds are `379100 + i + 10000*r` and `839105 + i + 10000*r`. These formulas apply to run 0. Other runs add `30000 * RUN_ID` to both seeds. Use `python scripts/reproduce.py --run-id 1` for the first alternative. The bootstrap seed stays fixed. The replay notebook uses a separate demonstration seed.

The published run had 566 submissions and 16 games at the 120-edit limit. Six games never reached par and contribute only to achievement among the three primary outcomes. The post-par comparison retains 183 puzzles.

## Troubleshooting

- **Missing runtime** — Set `BLS_SERVER` before starting the notebook. On Apple Silicon, restore the executable bit with `chmod +x runtime/llama-server` if your ZIP extractor removed it.
- **Download stopped** — Run the setup executable again to resume.
- **Server failed to start** — Read `inference.log` in the project folder. Run one live session at a time.
- **Replay blocked** — Open the exported HTML files directly in a browser.

See the [model credits and license](model/NOTICE) and [llama.cpp license](runtime/LICENSE).
