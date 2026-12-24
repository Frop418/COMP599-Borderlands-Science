# Borderlands Science player simulator

Alexandre Morin · McGill University · COMP 599

How closely can an agent reproduce human play? This project compares **individual moves** within a puzzle and **achievement, efficiency and persistence** across 194 puzzles. The agent receives the starting board, puzzle constraints and difficulty level. Recorded human moves are used for comparison only.

## Quick start

> [!IMPORTANT]
> **Run setup before opening a notebook.** It installs Python dependencies, downloads and assembles the 9.53 GB trained Qwen model, and tests live inference. No API key is required. Setup leaves JupyterLab closed.

1. [Download the project ZIP](https://github.com/Frop418/COMP599-Borderlands-Science/archive/refs/heads/main.zip) and extract it into a writable folder. You need an internet connection and **16 GB of free disk space**.
2. Run the setup file beside this README for your platform. Wait for **SETUP COMPLETE**.
3. Open [Replay](notebooks/COMP599_Replay.ipynb) locally and select **Run All**. Choose **COMP599 (Python 3.12)** or this installation’s `.venv` if prompted.

| Platform | Run once | Test status |
| --- | --- | --- |
| Apple Silicon Mac | Double-click `Setup_Model.command` | Tested with live Qwen |
| Windows x64 | Double-click `Setup_Model.bat` | Untested |
| Ubuntu x64 or ARM64 | Run `bash Setup_Model.command` in the extracted folder | Untested |

## System requirements

We recommend at least 16 GB of RAM. Keep the extracted project in the same location after setup. If you have multiple copies, check the full kernel path before running either notebook.

<details>
<summary>Dependencies, model download and platform details</summary>

Setup uses curl and uv to find or download Python 3.12. It installs [gameplay dependencies](requirements.txt) and [notebook dependencies](requirements-notebook.txt) in `.venv/` and registers the project kernel.

The code ZIP and [trained Qwen3.5-9B Q8_0 model](https://github.com/Frop418/COMP599-Borderlands-Science/releases/tag/trained-q8-v1) are separate downloads. Setup retrieves the five model parts automatically, checks their SHA-256 hashes and verifies the assembled file in `model/`. The adapter is already merged.

Apple Silicon uses the bundled llama.cpp server. Windows requires PowerShell. Ubuntu requires Bash, tar and sha256sum. Both use downloaded CPU builds. Intel Macs are untested and require a compatible `llama-server` on PATH before running `bash Setup_Model.command`.

</details>

## Running the notebooks

GitHub previews are static. Open the extracted folder in VS Code or use the included JupyterLab. Run one notebook at a time.

| Notebook | Purpose | Default |
| --- | --- | --- |
| [Replay](notebooks/COMP599_Replay.ipynb) | Watch the agent, the recorded player, then both side by side | `PUZZLE_ID = 189`, `SEED = 599` |
| [Statistics](notebooks/COMP599_Statistics.ipynb) | Compare 582 new simulations with 194 recorded games | `RUN_ID = 0`, `N_PUZZLES = 194` |

<details>
<summary>Select the correct kernel in VS Code</summary>

Open the extracted project folder in VS Code with the Python and Jupyter extensions installed. Open a notebook and click the kernel name at the top right. Choose **Select Another Kernel → Python Environments** and select this folder’s `.venv` (Python 3.12). If it is missing, use **Python: Select Interpreter → Enter interpreter path** in the command palette and select `.venv/bin/python` (macOS or Linux) or `.venv\Scripts\python.exe` (Windows). Then choose that environment in the notebook kernel picker. Repeat for the other notebook if needed.

</details>

<details>
<summary>Open JupyterLab manually</summary>

Run one command from the extracted folder. It opens Replay. Append `--statistics` to open Statistics instead.

**macOS or Linux**

```sh
.venv/bin/python scripts/start_notebook.py
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe scripts\start_notebook.py
```

</details>

### Replay a game

Run the five code cells in order. To change the game, edit Section 2 and **run that cell and all cells below it**. You can stop after the agent or the human replay.

| Section | What happens |
| --- | --- |
| 1. Environment | Confirms Python 3.12 and the project environment. |
| 2. Selection | `PUZZLE_ID` (1–194) selects a board and its human recording. `SEED` (a nonnegative integer) controls the agent’s random choices. |
| 3. Agent | Checks the model, runs live inference and displays the agent alone. |
| 4. Human | Displays the recorded human moves for the same puzzle. |
| 5. Comparison | Checks the starting boards and displays both games side by side. |

Try puzzle 189 with seeds 599 and 600. The human moves stay fixed. Each view has its own **Play** button and slider. Move the slider to zero to compare starting boards. Playback and the last two cells make no further model calls.

The agent saves `moves.json` and `agent.html` in `outputs/puzzle-<PUZZLE_ID>-seed-<SEED>-…/`. Sections 4 and 5 add `human.html` and `compare.html` to the same folder.

## Reproduce the study

In [Statistics](notebooks/COMP599_Statistics.ipynb), choose a mode in Section 2 **before selecting Run All**. Both modes run live local inference. Keep the computer awake.

| Mode | N_PUZZLES | Simulations | Output folder |
| --- | ---: | ---: | --- |
| Quick check | 5 | 15 | `outputs/quick-5-<RUN_ID>-…/` |
| Full study (default) | 194 | 582 | `outputs/paper-<RUN_ID>-…/` |

Keep `RUN_ID = 0` for the paper’s seed schedule. The quick check uses the first five puzzles and their original seeds. Use it to verify the pipeline only. Some confidence intervals may be unavailable with five puzzles, and the post-par share can be unstable. Compare the **full study** with the reference results below. Allow 30 minutes to several hours on CPU.

### Reference results

Compare the means in `results.csv` with the reported run below. Figure 2 labels **medians**, which can differ from these means.

| Outcome | Human mean | Agent mean | Agent − human (95% CI) |
| --- | ---: | ---: | ---: |
| Achievement (% of initial score deficit recovered) | 160.52% | 151.24% | −9.28 pp (−16.62 to −2.03) |
| Efficiency (points per move to par) | 1.22 | 1.30 | +0.08 (−0.02 to +0.18) |
| Persistence (edits after first reaching par) | 8.73 | 10.05 | +1.32 (−1.14 to +3.74) |

Par is the puzzle’s target score. Achievement can exceed 100% when the final score exceeds par. Differences in percentages are expressed in percentage points (pp).

Of 582 simulations, 566 submitted and 16 reached the 120-edit limit. Six never reached par, leaving 576 simulations for efficiency and persistence. The post-par analysis used 183 puzzles where all three simulations reached par and submitted.

### Output files

Each run creates a separate output folder. The notebook produces all seven files. The terminal command produces the five CSVs.

| Report | Files | What to check |
| --- | --- | --- |
| Table 2 | `table2.csv` | Six training rates calculated from aggregate counts |
| Section 3.1 | `summary.csv`, `postpar.csv` | Submissions, capped games and score changes after par |
| Sections 3.1–3.2 | `results.csv` | Means, move rates, differences and confidence intervals |
| Figure 2 | `distributions.csv`, `figure2.png` | Outcome distributions and medians |
| Figure 3 | `figure3.png` | Placement, edits after par and immediate reversals |

<details>
<summary>Seeds and confidence intervals</summary>

Change `RUN_ID` to another nonnegative integer and rerun from Section 2 to vary sampling on the same puzzles. Hardware and runtime differences can affect sampled moves even with identical seeds.

For zero-based puzzle index `i` and replicate `r` (0, 1 or 2), the offset is `i + 10000*r + 30000*RUN_ID`. Goal sampling uses `379100 + offset` and move selection uses `839105 + offset`. Qwen inference and bootstrap sampling each use seed 599. Replay uses a separate seed schedule.

Pointwise 95% confidence intervals use 5,000 paired bootstrap samples. Each resampled puzzle retains its human game and all three simulations. Move rates pool eligible transitions.

</details>

## Data and model

The study used non-skipped level 6–8 submissions from nine public Borderlands Science batches accessed through [McGill’s citizen science dataset](https://dataset.cs.mcgill.ca/citizen-science-games/) with Brain Drain 1.0.1 (manifest `1797613798`, category `pareto_close`). We excluded games that never reached par or whose replay failed to reproduce the submitted board or score.

Four held-out batches supplied 69 level 6, 64 level 7 and 61 level 8 games. [Puzzle definitions and scores](data/cases.json) correspond by index to [recorded edits](data/human_edits.json). The evaluation uses no individual player history.

Before first reaching par, the [agent](agent/player/) gives equal weight to Qwen and Markov probabilities for edit categories. The Markov policy chooses among edits within each category. After reaching par, the Markov policy ranks edits and a logistic model estimates when to submit. Submission requires a current score at or above par.

**Reproduction scope.** This package evaluates the trained agent. It excludes the original training logs and training pipeline. [The evaluation script](scripts/reproduce.py) reconstructs Table 2 from aggregate counts for 80,317 training games.

<details>
<summary>Optional terminal commands and custom puzzles</summary>

Run these commands from the project folder after setup. On Windows, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.

| Task | Command |
| --- | --- |
| Watch the [built-in level 6 puzzle](agent/core/demo.json) | `.venv/bin/python scripts/play.py --seed 599 --watch` |
| Save a custom game | `.venv/bin/python scripts/play.py puzzle.json --seed 42 > replay.json` |
| Check five puzzles | `.venv/bin/python scripts/reproduce.py --run-id 0 --n-puzzles 5` |
| Generate the study CSVs | `.venv/bin/python scripts/reproduce.py --run-id 0` |

The terminal demo uses a fixed board. For a custom puzzle, copy `agent/core/demo.json` to `puzzle.json` and edit the columns, guides, level (6–8), par and gap budget. List columns and guides from bottom to top. Start below par with a positive gap budget.

</details>

## Repository layout

- [notebooks/](notebooks/) contains the two entry points. [scripts/](scripts/) handles setup, replay and evaluation.
- [agent/](agent/) contains the decision policy and learned parameters. [data/](data/) contains the evaluation games.
- [model/](model/) holds checkpoint metadata and the downloaded model. [runtime/](runtime/) contains the Apple Silicon server.

## Troubleshooting

| Problem | Action |
| --- | --- |
| Setup does not open | Run `bash Setup_Model.command` on macOS or Linux, or `.\Setup_Model.bat` in PowerShell from the project folder. |
| Download interrupted | Check disk space and rerun setup in the same folder to resume. |
| Model checksum failed | Move the affected file out of `model/` and rerun setup. |
| Kernel missing or incorrect | Select this project’s `.venv` interpreter. Check that the path belongs to the folder you opened, even if two kernels show the same version. |
| Live inference failed | Close other simulator sessions and inspect `inference.log` in the project folder. |
| Replay blank | Open the HTML file linked under the relevant cell in a browser. |

For unresolved problems, [open an issue](https://github.com/Frop418/COMP599-Borderlands-Science/issues) with your operating system, the failing step and the error message. Remove personal paths and credentials.

## Disclosure of AI use

I used ChatGPT and Codex to help design the agent, write and debug the Python code, develop the Jupyter notebooks and setup scripts, and prepare this README. I also used these tools to run simulations, analyse results, create figures, test reproducibility from a fresh download, and draft and revise the report.

During gameplay, the agent queries the adapted Qwen3.5-9B model locally to help select moves before reaching par. The human replays come from recorded Borderlands Science submissions.

## References and licenses

- Sarrazin-Gendron, R., Ghasemloo Gheidari, P., Butyaev, A., et al. (2025). [Improving microbial phylogeny with citizen science within a mass-market video game](https://doi.org/10.1038/s41587-024-02175-6). *Nature Biotechnology*, 43, 76–84.
- Qwen Team. [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B). See the [model notice](model/NOTICE) for the Unsloth quantization, trained update and checksums.
- [llama.cpp b13559](https://github.com/ggml-org/llama.cpp/releases/tag/b13559) provides local inference.

The [model license](model/LICENSE) and [runtime license](runtime/LICENSE) cover their respective components. No separate license is specified for the original project code or bundled gameplay data.
