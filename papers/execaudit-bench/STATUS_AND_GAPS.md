# ExecAudit-Bench Paper Status and Open Gaps

## Grounded Empirical Basis

Every metric, case count, upstream PR citation, and failure mode in `main.tex` derives strictly from committed repository artifacts on commit `61f1920`:

- **Evaluated v2 split (`n=30`):** `benchmarks/execaudit_v2/{schema.py,grader.py,runner.py,test_execaudit_v2.py}` and `benchmarks/execaudit_v2/cases/` (`ext_01..ext_15` from 11 independent repositories + `ctrl_01..ctrl_15` across 3 hard clean control strata, plus 6 segregated public dev cases in `benchmarks/de_bench_pilot/`).
- **Implemented and verified v2.1 release (`n=50`):** `20` verified 2026 external GitHub PRs across `16` independent repositories (adding `keras`, `transformers`, `vllm`, `mlflow`, and `dspy`) plus `30` hard clean controls (`12` minimal-corrected, `10` suspicious-valid, `8` independent natural). Verified `50/50` PASS with `0` spoiler violations in `19.9s` CPU, halving the `0/N` one-sided 95% Clopper-Pearson upper FPR bound from `18.1%` (`N=15`) to `9.5%` (`N=30`).
- **450-run, 3-lab empirical baseline matrix:** `benchmarks/execaudit_v2/results/multimodel_baseline_n30_3lab.json` (`15` evaluator rows across Mistral, Zhipu GLM, DeepSeek, and a static AST linter over `M_lint`, `M0`, `M1`, and `M2`; `0` numpy sandbox errors; EUR 0.1736 Mistral API spend + EUR 0.00 Vibe OIDC).
- **Headline cross-lab findings:** Static `M1` code reading diverges sharply across labs on false alarms (`FPR=0.467-0.800` on Mistral API vs. `0.000` on `zai-glm-5-3` and `0.067` on `deepseek-v4-1-flash-1017`), yet even low-FPR static reasoners lag on hidden-twin diagnostic discrimination (`DiagDisc=0.400` GLM, `0.733` DeepSeek). Sandboxed `M2` execution lifts `DiagDisc` universally to `0.933-1.000` across all three labs and reaches new `Audit@1` highs (`0.833` on `zai-glm-5-3`, `0.800` on `deepseek-v4-1-flash-1017`, `0.733` on both Mistral agents).

## Verification Gates

- Programmatic vector figures (`make_figures.py`): 3 vector PDF figures generated directly from `multimodel_baseline_n30_3lab.json` and `case_meta.json`, visually inspected via `pdftoppm`.
- LaTeX build (`pdflatex` + `bibtex` + `3x pdflatex`): verified for `<= 10.0`-page anonymous double-blind main body (`References` on p. 11), `0` errors, `0` warnings, `0` undefined references/citations, and `0` Overfull/Underfull hboxes.
- Prose audit (`plain-writing/check.py`): verified exit code `0` on `main.tex`, `README.md`, and `STATUS_AND_GAPS.md`.
- Bibliography verification: all 19 references in `refs.bib` checked via web search for exact author lists, titles, years, venues, and arXiv IDs.

## Remaining Scope Boundaries and Next Steps

1. **Full 50-case v2.1 multi-lab evaluation and `n=120` target:** Run the 3-lab matrix plus additional frontier providers (Claude, GPT/Codex, Gemini), local open-weight models, `scicode-lint` (`arXiv:2603.17893`), held-out-repo classifiers, and blinded human experts on the verified 50-case v2.1 suite. Reaching `60+60` (`n=120`) across at least 30 repositories will lower the `0/60` one-sided 95% upper FPR bound to `4.87%`.
2. **Runtime diversity:** Non-Mistral models (`zai-glm-5-3` and `deepseek-v4-1-flash-1017`) ran through the Mistral Vibe OIDC runtime; evaluating native API harnesses alongside Vibe will separate harness effects from model capability.
3. **Separate Historical vs. Minimized strata:** Current external cases belong to the CPU-fast `external_historical_minimized` stratum. Adding pinned multi-file `historical_repo` snapshots (reported strictly separately) will measure repository navigation difficulty alongside core methodological reasoning.
4. **Dual causal and strict scoring:** Because taxonomy-free `CausalAudit@1` (`0.867-0.933`) exceeds strict `Audit@1` (`0.733-0.833`) across all four `M2` agents due to shared label boundary swaps (`ext_06`, `T3` vs. `T5`), both endpoints are now reported side by side.
