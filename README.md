# Masked Diffusion (MDLM) for Sudoku and Samurai Sudoku

A masked diffusion language model (MDLM) trained from scratch in PyTorch to solve 9x9 Sudoku and 16x16 Samurai Sudoku. Built by Nick Baldev as his part of a team project for CS 441 (Applied Machine Learning) at the University of Illinois Urbana-Champaign, Fall 2026.

The team compared three ways of generating answers to constraint problems: autoregressive models, masked diffusion models (this repo), and Next-Concept Models (NCM), which plan the whole board at a coarse level before filling in details. The team's full codebase, including NCM and the other baselines, lives in the team repository `juniper-halo/ncm-constraint-solving`.

## How it works

- **Training:** take a solved board, hide a random share of the cells that are not clues, and train a transformer to predict the hidden digits.
- **Solving:** start from the puzzle, predict every blank cell at once, keep the predictions the model is most confident about, and repeat. 12 passes by default, the same number NCM uses.
- **Model:** a plain transformer encoder with 8 layers, width 256 and 8 attention heads (about 6.3M parameters), trained from scratch.
- **Augmentation:** each training batch is turned into a different valid puzzle (digit relabeling, plus row/column moves and transposes for 9x9, or flips and a transpose for Samurai).

### Samurai Sudoku

A Samurai board is 5 overlapping 16x16 grids (1,280 cells). The center grid shares a 4x4 box with each corner grid. To make this practical:

- Each grid goes through attention separately, and the two copies of every shared cell are averaged after each layer, so information passes between grids. This needs 5x less attention compute than attending over all 1,280 cells at once.
- Every cell gets a row, column, box and grid embedding.
- Both copies of a shared cell are always hidden or shown together.

## Results

All scores are on held-out puzzles the model never trained on (checked for zero overlap with the training set).

### 9x9 Sudoku (hardest puzzles, 30 clues, 714 test puzzles)

| | Result |
|---|---|
| Puzzles solved | **93.6%** (95% interval 91.7% to 95.2%) |
| Blank cells correct | 97.8% |
| Rule violations per board | 0.22 (random digits: 93.7) |
| Time per puzzle | 5.9 ms |

For comparison, the team's NCM runs on the same 30-clue puzzle set solved 25-28% at a similar size (6.4M parameters, same number of training boards) and 84-89% at 4x the size (25.5M parameters, trained on 10x as many boards). Those runs were scored on all 914 validation puzzles, of which this test set is a subset.

### Samurai Sudoku 16x16 (6,000 test puzzles)

| | Result |
|---|---|
| Puzzles solved | 6.7% overall (easy 19.5%, medium 0%, hard 0%) |
| All cells correct | 87.0% |
| Blank cells correct | 77.3% |
| Rule violations per board | 35.1 (random digits: 1,223) |

## Ablations

**Fill-in order and number of passes (9x9, no retraining):**

| Passes | Most confident first | Random order |
|---|---|---|
| 1 | 3.5% | 3.5% |
| 2 | 51.7% | 7.1% |
| 4 | 81.9% | 18.3% |
| 8 | 90.2% | 28.3% |
| 12 | 93.6% | 34.5% |
| 25 | 95.1% | 42.9% |
| 51 | 96.1% | 47.9% |

At 12 passes, 437 puzzles were solved only with confident ordering and 1 only with random ordering (McNemar p = 1.2e-129).

**Puzzle difficulty (9x9, trained only on 30-clue puzzles):** 99.9% solved at 40 clues, 98.9% at 35 and 93.6% at 30.

**Retrained variants (9x9, 5,000 training steps each):**

| Variant | Solved |
|---|---|
| Baseline (8 layers, width 256, augmentation) | 79.7% |
| No augmentation | 81.7% |
| 4 layers | 65.7% |
| Width 128 | 76.1% |

**Number of passes (Samurai, 500 hard puzzles):** rule violations per board fall from 68.2 at 12 passes to 51.3 at 25, 41.8 at 50 and 34.9 at 100.

Full outputs are in [`results/`](results) and in the notebooks themselves.

## Files

| File | What it is |
|---|---|
| [`notebooks/MDLM_Sudoku.ipynb`](notebooks/MDLM_Sudoku.ipynb) | 9x9 model: training, evaluation and ablations |
| [`notebooks/MDLM_Samurai.ipynb`](notebooks/MDLM_Samurai.ipynb) | Samurai model: training, evaluation and ablations |
| [`results/sudoku9_results.txt`](results/sudoku9_results.txt) | All 9x9 results |
| [`results/samurai16_v2_results.txt`](results/samurai16_v2_results.txt) | All Samurai results |

## Running it

The notebooks download the puzzles from the team's Hugging Face dataset, `ncm-constraint-solving/ncm-constraint-solving` (`sudoku9/` for 9x9, `samurai_sudoku_v2/` for Samurai), so they ask for a Hugging Face token with read access.

- **9x9:** open in Google Colab with a T4 GPU and run all cells. Training takes about 2.5 hours, and the retrained ablations about 1 more hour. Checkpoints are saved to Google Drive every 1,000 steps, and a rerun continues from the last one.
- **Samurai:** needs a GPU with at least 16 GB of memory. It was run on an A100 slice through Illinois Computes Research Notebooks, where training took about an hour. Checkpoints are saved every 500 steps.

## Credits

The puzzles were generated by the team's code and are shared on Hugging Face by the team. NCM numbers come from teammates' runs.
