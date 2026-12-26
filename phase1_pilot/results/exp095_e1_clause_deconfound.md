# EXP-095 Stage 1 (`E1`) — Prompt-Clause De-Confound Report (real)

- **Domain:** `math_templated` (`n = 160`)
- **`E1_GATE` Verdict:** **`PACKAGE_INTERACTION`**
- **Elapsed:** `3299.06s`

## Main Effects (`2x2x2` Orthogonal Factorial: `brief_steps` × `deference_follow` × `legacy_banner`)

| Reader | `clean` Acc (Tok) | `legacy` Acc (Tok) | Total ΔAcc (ΔTok) | `Δ_follow` Acc (Holm p, ΔTok) | `Δ_brief` Acc (Holm p, ΔTok) | `Δ_banner` Acc (Holm p, ΔTok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` | 98.1% (154.5) | 80.6% (133.4) | -17.5 pp (-21.1) | -6.9 pp (p=0.00549, -7.6) | -6.9 pp (p=0.0425, -9.9) | -3.8 pp (p=0.0425, -14.1) |
| `microsoft/phi-4` | 100.0% (197.7) | 83.1% (132.7) | -16.9 pp (-65.0) | -5.2 pp (p=1, -36.7) | -5.2 pp (p=1, -13.2) | -3.3 pp (p=1, -3.7) |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | 80.0% (113.2) | 68.1% (89.1) | -11.9 pp (-24.1) | -6.6 pp (p=0.0333, -12.7) | -6.9 pp (p=0.018, -27.3) | +3.4 pp (p=0.248, +18.7) |
