# Borderlands Science player simulator

Alexandre Morin · McGill University · COMP 599

This project tests how closely a trained agent reproduces human play in Borderlands Science. The agent combines a Markov policy with local Qwen3.5-9B inference before reaching the target score (par). It plays independently of the recorded human moves, which are used for replay and evaluation.

## Quick start

> [!IMPORTANT]
> **Run setup once before opening either notebook.** Setup prepares the project without opening JupyterLab or starting the experiment.

1. [Download the latest project ZIP](https://github.com/Frop418/COMP599-Borderlands-Science/archive/refs/heads/main.zip) and extract it into a writable folder. Allow **16 GB of free disk space** and an internet connection. We recommend **16 GB of RAM** or more.
2. Run the setup file beside this README. On **Apple Silicon Macs**, double-click `Setup_Model.command`. On **Windows x64**, double-click `Setup_Model.bat`. On **Ubuntu x64 or ARM64**, run `bash Setup_Model.command` from the extracted folder.
3. When you see **SETUP COMPLETE**, open a file from [notebooks/](notebooks/) locally and select **Run All**. If prompted for a kernel, choose **COMP599 (Python 3.12)** or the Python interpreter in this project’s `.venv` folder.

| Start here | What it does | Default setting |
| --- | --- | --- |
| [COMP599_Replay.ipynb](notebooks/COMP599_Replay.ipynb) | Plays one puzzle and shows the agent and human side by side | `SEED = 599` |
| [COMP599_Statistics.ipynb](notebooks/COMP599_Statistics.ipynb) | Runs 582 new simulations and generates the study tables and figures | `RUN_ID = 0` |

Start with **Replay** to check your installation. GitHub displays a static preview. If you need a local notebook editor, [open the included JupyterLab](#open-jupyterlab).

## Installation

Setup uses curl and uv to prepare Python 3.12 in `.venv/`. No separate Python installation or API key is required. The installer reads both dependency files automatically.

| Dependency file | Packages | Purpose |
| --- | --- | --- |
| [requirements.txt](requirements.txt) | NumPy | Gameplay and model calculations |
| [requirements-notebook.txt](requirements-notebook.txt) | JupyterLab, IPykernel, Numba, Matplotlib and socksio | Notebook execution, accelerated simulation, figures and proxy support |

### Model and runtime

The [trained Qwen3.5-9B Q8_0 checkpoint](https://github.com/Frop418/COMP599-Borderlands-Science/releases/tag/trained-q8-v1) is hosted separately from the code ZIP. Setup downloads the five parts, verifies their SHA-256 checksums and joins them into a single **9.53 GB** file in `model/`. The trained adapter is already included. Setup then tests a live prediction, stops the temporary server and registers the notebook kernel.

| Platform | Runtime and prerequisites |
| --- | --- |
| macOS, Apple Silicon | Bundled llama.cpp server. Tested on Apple Silicon. |
| Windows x64 | PowerShell downloads the installer. Setup installs the CPU runtime. |
| Ubuntu x64 or ARM64 | Setup downloads the matching CPU build. Requires Bash, tar and sha256sum. |
| macOS, Intel | Install a compatible `llama-server` on your PATH before running `bash Setup_Model.command`. |

### Open JupyterLab

Skip this step if you already use a local notebook editor. Otherwise, run the command for your platform from the extracted project folder. The JupyterLab command opens Replay by default. Add `--statistics` to open Statistics instead.

**macOS or Linux**

```sh
.venv/bin/python scripts/start_notebook.py
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe scripts\start_notebook.py
```

## Replay a game

Run [COMP599_Replay.ipynb](notebooks/COMP599_Replay.ipynb) and press **Play** or move the slider to inspect individual edits. The comparison aligns the two games by edit number. The shorter game stays on its final board.

With `SEED = 599`, the Apple Silicon test selected **puzzle 175 of 194, level 7**. The agent made 6 live Qwen calls and 7 edits. The recorded player made 14 edits. To try another game, change `SEED` to a nonnegative integer and rerun from the second code cell. The seed controls both puzzle selection and agent sampling. Different seeds can select the same puzzle.

Each run creates a new `outputs/seed-<SEED>-…/` folder containing `moves.json` and three standalone replays, `agent.html`, `human.html` and `compare.html`.

## Reproduce the study

Run [COMP599_Statistics.ipynb](notebooks/COMP599_Statistics.ipynb) with **`RUN_ID = 0`** for the paper’s seed schedule. The notebook compares one recorded human game with three fresh simulations on each of 194 puzzles. Allow at least 30 minutes and potentially several hours on CPU. Keep the computer awake and run one notebook at a time.

To repeat the experiment with different sampling seeds, set `RUN_ID` to another nonnegative integer and rerun from Section 2. The puzzle set stays fixed. Hardware and runtime differences can affect sampled moves, so the same seeds do not guarantee identical results.

### Outputs

Each run creates a new `outputs/paper-<RUN_ID>-…/` folder. Both interfaces produce five CSV files. Only the notebook renders the figures.

| File | Paper reference | Contents |
| --- | --- | --- |
| `table2.csv` | Table 2 | Six behavioural rates from aggregate counts for 80,317 training games |
| `summary.csv` | Section 3.1 | Submissions, capped games, complete puzzles and share of the achievement gap after par |
| `distributions.csv`, `figure2.png` | Figure 2 | Sample sizes and percentiles for achievement, efficiency and persistence |
| `postpar.csv` | Section 3.1 | Achievement at par and submission, change after par and persistence on complete puzzles |
| `results.csv` | Sections 3.1 and 3.2 | Outcome means, move and stopping rates, differences and 95% confidence intervals |
| `figure3.png` | Figure 3 | Placement, edits after par and immediate reversals |

**Published run.** Of 582 simulations, 566 ended in submission and 16 reached the 120-edit limit. Six of those 16 never reached par and contributed only to achievement among the three primary outcomes. The post-par analysis retained 183 puzzles on which all three simulations reached par and submitted.

<details>
<summary>Statistical methods and seed schedule</summary>

Differences are agent minus human. Differences between rates are in percentage points. Pointwise 95% confidence intervals use 5,000 paired bootstrap samples. Each resampled puzzle retains its human game and all three simulations. Move rates pool eligible transitions.

For zero-based puzzle index `i` and replicate `r` (0, 1 or 2), the offset is `i + 10000*r + 30000*RUN_ID`. Goal sampling uses `379100 + offset` and move selection uses `839105 + offset`. Qwen inference and bootstrap sampling each use seed 599. The replay notebook has an independent demonstration seed.

The evaluation uses the original puzzle order and no personal player history. Table 2 uses the aggregate counts in [scripts/reproduce.py](scripts/reproduce.py). The original training logs are excluded.

</details>

## Optional command-line use

Run these commands from the project folder after setup. On Windows, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.

| Task | Command |
| --- | --- |
| Watch the [built-in level 6 puzzle](agent/core/demo.json) | `.venv/bin/python scripts/play.py --seed 599 --watch` |
| Save a custom game transcript | `.venv/bin/python scripts/play.py puzzle.json --seed 42 > replay.json` |
| Reproduce the study CSV files | `.venv/bin/python scripts/reproduce.py --run-id 0` |

The terminal demo uses a fixed board, so its seed controls only the agent. For a custom puzzle, copy `agent/core/demo.json` to `puzzle.json` and edit the columns, guides, level (6–8), par and gap budget. List columns and guides from bottom to top. Start below par with a positive gap budget.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Setup does not open | From the extracted folder, run `bash Setup_Model.command` on macOS or Linux, or `.\Setup_Model.bat` in PowerShell. |
| A download stops | Check free disk space and your connection, then rerun setup in the same folder to resume. |
| A checksum fails | For a damaged model part or checkpoint, move the affected file out of `model/` and rerun setup. |
| Notebook uses the wrong environment | Select this project’s `.venv` interpreter. If you moved the folder or changed copies, rerun setup and restart the editor. |
| Live inference fails | Close other simulator sessions and check `inference.log`. For a custom runtime, set `BLS_SERVER` to the executable’s absolute path before starting setup and your editor. |
| Replay controls are blank | Open `compare.html` in the latest replay output folder with a browser. |

## Repository structure

| Directory | Contents |
| --- | --- |
| [notebooks/](notebooks/) | Interactive replay and statistical evaluation |
| [agent/](agent/) | Board rules, decision policy, trained parameters and adapter |
| [data/](data/) | Study puzzles, human scores and recorded edits |
| [scripts/](scripts/) | Installation, inference, playback and analysis code |
| [model/](model/) | Model checksums, license and provenance |
| [runtime/](runtime/) | Apple Silicon inference server and libraries |

## Licenses

See the [Qwen model notice](model/NOTICE), [model license](model/LICENSE) and [llama.cpp license](runtime/LICENSE).
