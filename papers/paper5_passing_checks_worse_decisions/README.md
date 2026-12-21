# When Passing Checks Make Decisions Worse

Complete manuscript in `queelius/verification-stack` (`papers/paper5_passing_checks_worse_decisions/`).

- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`)
- **Core live studies:**
  - `EXP-082` live unselected math delegation (`phase1_pilot/results/exp082_unselected_delegation.json`)
  - `EXP-083` live prospective MBPP Python code delegation (`phase1_pilot/results/exp083_live_code_delegation.json`), which resolves the retrospective code-replay gap (`EXP-062` and `EXP-063`) and maps the `FAIL`-capture vs. false-`PASS` boundary condition
  - `EXP-084` four-architecture nonlinear phone-sensor encoder check (`phase1_pilot/results/exp084_nonlinear_sensor_reversal.json`), which resolves the 6-D linear sensor bottleneck gap (`EXP-076` to `EXP-078`) across `linear_6`, `mlp_6`, `cnn1d_6`, and `mlp_16`
- **Cross-domain synthesis:** Also synthesizes `EXP-060` to `EXP-063`, `EXP-064` to `EXP-075` (Wikipedia navigation), `EXP-076` to `EXP-078` (linear phone sensors), and `EXP-079` to `EXP-081` (discrete note search and ExIt).

## Rebuilding Figures, Tables, and PDF

```bash
cd papers/paper5_passing_checks_worse_decisions
uv run --with matplotlib --with numpy python3 make_figures.py
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Pass `--results-dir /path/to/phase1_pilot/results` to `make_figures.py` if building from an isolated worktree whose local `phase1_pilot/results/` does not yet contain the JSON files.

`make_figures.py` reads `exp082_unselected_delegation.json`, `exp083_live_code_delegation.json`, and `exp084_nonlinear_sensor_reversal.json` directly to generate `figs/fig1_exp082_delegation.pdf`, `figs/fig2_exp083_code_delegation.pdf`, `figs/fig3_exp084_sensor_reversal.pdf`, `tables/exp082_main.tex`, `tables/exp082_strata.tex`, `tables/exp083_main.tex`, `tables/exp083_strata.tex`, and `tables/exp084_main.tex` with zero hand-transcribed numbers.
