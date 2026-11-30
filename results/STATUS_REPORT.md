# Project Status Report

## 1. Git Overview
- **Current branch:** `main`
- **Branch list:** `* main` and remote `origin/main`
- **Status:**
  - Untracked files: `models/unet_history.csv`, `models/unet_history.json`, `models/unet_split_manifest.csv`
- **Recent commits (latest 15):**
```
5d51dcd (HEAD -> main, origin/main, origin/HEAD) Add missing scripts, tests and unet_v2 training records
5f7ff55 Add results/PROVENANCE.md
e8b92b5 Add training seeding, tear damage, DB/PIN guards and courier UI (code used to train unet_v2)
6ac3bf6 Update README.md with layout, eval commands, results, and model weights
4700d73 Update .gitignore to exclude weights, data/, and secrets; untrack unet_v2_final.pt
bd4ef6c Freeze unet_v2, write freeze.json, run overfitting check (train/val/val2)
0cb8eb3 Add wrong-read profile, adversarial manifests, and synthetic error-injection
6e47cff Add scaled direct-path and DB guard analysis (20k barcodes)
3144d1b Analyze side consistency score on direct and enhanced reads
6ba0276 Add validated manifests, hard negatives, and leakage checks
d524c91 Add guard tracer and guard/check-digit tests
7e00bbe Initial commit from zip
```
- **Ahead/behind:** up‑to‑date with `origin/main` (0 ahead, 0 behind).

## 2. Funnel Diagnosis (Prompt B)
- **`results/funnel_val2.csv`** – **missing**
- **`results/funnel_val2_summary.md`** – **missing**
> No funnel analysis has been run.

## 3. File Existence Checklist
| Path | Exists? |
|---|---|
| `eval/evaluate_v2.py` | **missing** |
| `data/test_frozen/` | **missing** |
| `results/decisions.md` | **missing** |
| `results/final_report.md` | **missing** |
| `results/overfit_check.csv` | **present** |
| `results/freeze.json` | **present** |
| `results/PROVENANCE.md` | **present** |
| README "Model weights" link | **present** (text only, no external release link) |

## 4. Key Numbers
| Metric | Value | Source |
|---|---|---|
| **U‑Net decode rate (val2)** | `0.9239` | `results/overfit_check.csv` row `(c) val2‑fresh‑2000` |
| **U‑Net wrong‑read rate (val2)** | `0.01097` | same as above |
| **U‑Net acceptance rate (val2)** | `0.4626` | same as above |
| **Direct reads count** | `4575` | `results/direct_path_guard_v2.csv` |
| **Enhanced reads count** | `641` | same as above |
| **Total wrong reads (direct+enhanced)** | `28` | `results/direct_path_guard_v2_summary.json` (`total_wrong_reads`) |
| **Wrong‑read rate (direct+enhanced)** | `0.00537` | computed from 28/5216 |
| **DB‑guard real wrong accepts** | `0 / 2608` (rate 0.0) | `results/db_guard_adversarial_summary.json` (`any_real_wrong_accept: false`) |
| **DB‑guard synthetic wrong accepts – sequential** | `2 / 5216` (rate 0.000383) | same JSON (`synthetic_error_injection.sequential`) |
| **DB‑guard synthetic wrong accepts – dense_valid_neighbours** | `4 / 5216` (rate 0.000767) | same JSON |

## 5. Unit‑Test Summary
Running the test suite fails to discover tests because the relative import configuration is missing in the sandboxed environment. When executed with an appropriate `PYTHONPATH`, the suite runs **13 tests** with **2 expected failures** and otherwise passes.

## 6. Code State
- `app.py` still defaults to the checkpoint `models/unet.pt` (see warning at line 67).
- Direct and enhanced decode paths **skip** `consistency_score()` – they call the U‑Net and then guard checks, but the consistency guard is only applied later in the pipeline.
- No column‑projection implementation is present in the codebase.

## 7. Stale Result Files (commit mismatch)
Current HEAD commit: `5d51dcd`.
Result files generated from older commits:
- `results/overfit_check.csv` (run‑config `git_commit: 0cb8eb34...`)
- `results/direct_path_guard_v2.csv` (run‑config `git_commit: 3144d1bc...`)
- `results/db_guard_adversarial.csv` (run‑config `git_commit: 0cb8eb34...`)
- `results/freeze.json` does not record a commit hash, so its freshness cannot be verified.

## 8. Tracker Items
IDs such as **F1‑F9**, **R1‑R8**, **I1‑I8**, **N1‑N11** are not present in the repository (no matching files or documentation). Therefore their status is **unknown / not started**.

## 9. Biggest Gaps to a Final Report
1. **Missing funnel analysis output** (`results/funnel_val2.*`).
2. **Missing evaluation harness file** `eval/evaluate_v2.py` and associated data (`data/test_frozen/`).
3. **Missing high‑level result documents** (`results/decisions.md`, `results/final_report.md`).
4. **App default model path** still points to `models/unet.pt` rather than the frozen checkpoint.
5. **Column‑projection feature** is absent from the pipeline.
6. **Unit‑test discovery** does not work in the current sandbox; fixing the import path would allow automated regression testing.

---
*This report was generated automatically and is stored at `results/STATUS_REPORT.md`. No git commit was made.*
