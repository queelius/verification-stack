# ExecAudit-Bench Paper Status and Open Gaps

## Grounded Empirical Basis

Every metric, case count, upstream PR citation, and failure mode in `main.tex` derives strictly from committed repository artifacts on commit `9dff564`:

- **Benchmark corpus and grader:** `benchmarks/execaudit_v2/{schema.py,grader.py,runner.py,test_execaudit_v2.py}` and `benchmarks/execaudit_v2/cases/` (30 blinded cases: 15 real merged 2026 external GitHub PRs across 11 repositories + 15 hard 3-stratum clean negative controls, plus 6 segregated public dev cases in `benchmarks/de_bench_pilot/`).
- **Integrity verification:** `runner --verify-all` passed 30/30 with 0 spoiler violations in 4.28s on reference CPU hardware (`CLM-240`, commit `edbeb9f`, reproduced in 4.19s during manuscript assembly); Reference Oracle scores 1.000 across all metrics and trivial `always_flag` / `always_valid` score 0.000 on Youden's J.
- **270-run empirical baseline matrix:** `benchmarks/execaudit_v2/results/multimodel_baseline_n30.json` (9 evaluators across `M_lint`, `M0`, `M1`, and `M2`, 100% parse compliance, 0 numpy sandbox errors, EUR 0.1736 Mistral API spend + EUR 0.00 Vibe OIDC).

## Verification Gates (Completed)

- Programmatic vector figures (`make_figures.py`): 3 vector PDF figures generated directly from JSON artifacts and visually inspected via `pdftoppm`.
- LaTeX build (`pdflatex` + `bibtex` + `2x pdflatex`): verified for 0 errors, 0 warnings, 0 undefined references/citations, and 0 Overfull/Underfull hboxes.
- Prose audit (`plain-writing/check.py`): verified exit code 0 on `main.tex`.
- Bibliography verification: all 19 references in `refs.bib` checked via web search for exact author lists, titles, years, venues, and arXiv IDs.

## Known Scope Limits and v2.1 Pre-Submission Roadmap

1. **Statistical power at `n=30` (`15+15`):** Observing 2/15 false positives yields a two-sided 95% Clopper-Pearson interval of `[1.7%, 40.5%]` (and 0/15 still bounds one-sided 95% FPR only at `18.1%`). Scaling to `60+60` (`n=120`) across at least 30 repositories (max 2 cases/repo) lowers the `0/60` one-sided 95% FPR bound to `4.87%`.
2. **Multi-provider and non-LLM baselines:** Current results evaluate Mistral API models (`M0`/`M1`), Mistral Vibe agents (`M2`), and a deterministic 9-rule AST linter (`M_lint`). Camera-ready / v2.1 should add multi-lab frontier agents (Claude, Codex/OpenAI, Gemini), open-weight models on local GPUs, `scicode-lint` (`arXiv:2603.17893`), trained residual-leakage classifiers under held-out-repo cross-validation, and a blinded human expert subset.
3. **Separate Historical vs. Minimized strata:** Current v2 cases belong to the `external_historical_minimized` CPU stratum. Adding pinned multi-file historical repository snapshots in v2.1 (reported strictly separately from minimized cases) will measure repository navigation difficulty alongside core methodological reasoning.
4. **Taxonomy boundary refinement:** Under `M2`, `mistral-5-0-flash` achieved `15/15` hidden-twin discrimination and `15/15` direction accuracy yet lost all 6 flawed `Audit@1` points on single-label taxonomy disagreements (mainly `T3` vs. `T5`). Reporting a taxonomy-free `CausalAudit@1` alongside strict `Audit@1` and sharpening boundary definitions in v2.1 will separate causal falsification skill from label ambiguity.
