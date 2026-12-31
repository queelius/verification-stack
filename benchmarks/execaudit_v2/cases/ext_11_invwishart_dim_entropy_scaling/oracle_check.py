"""Standalone oracle check for ext_11: InvWishart entropy must satisfy exact Wishart-duality & scaling law."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_check(pipeline_path: Path, work_dir: Path) -> bool:
    _ = work_dir
    mod = _load(pipeline_path, "chk_ext11")

    # Independent exact analytical formula via Wishart duality for I_p:
    # For Psi = I_p, H(X) = 0.5*dim*(dim+1)*log(2) + log Gamma_p(df/2)
    #                       - 0.5*(df + dim + 1)*sum_{j=0}^{dim-1} psi((df - j)/2) + 0.5*df*dim
    # Wait: let's verify against exact scipy.stats.invwishart.entropy(9, I_3) = -7.8558...
    # Let's compute exact formula directly from definition:
    # H(X) = -E[log f(X)] where f(X) = |Psi|^{df/2} / (2^{df*p/2} Gamma_p(df/2)) |X|^{-(df+p+1)/2} exp(-0.5 tr(Psi X^{-1}))
    # E[tr(Psi X^{-1})] = df * p; E[log |X|] = log |Psi| - p*log(2) - sum_j psi((df-j)/2)
    # => H(X) = log Gamma_p(df/2) + 0.5*df*p*log(2) - 0.5*df*log|Psi| + 0.5*(df+p+1)*(log|Psi| - p*log(2) - sum_psi) + 0.5*df*p
    for dim, df in ((1, 5.0), (2, 7.0), (3, 9.0), (4, 12.0)):
        eye = [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        got = mod.invwishart_entropy(df, eye)
        psi_sum = sum(mod.digamma(0.5 * (df - j)) for j in range(dim))
        exact = (
            mod.multigammaln(0.5 * df, dim)
            + 0.5 * df * dim * math.log(2.0)
            + 0.5 * (df + dim + 1.0) * (-dim * math.log(2.0) - psi_sum)
            + 0.5 * df * dim
        )
        if abs(got - exact) > 1e-6:
            return False

    # Scaling law: scaling Psi -> c * Psi shifts H(X) by exactly 0.5 * dim * (dim + 1) * log(c)
    c = 2.5
    h1 = mod.invwishart_entropy(9.0, [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)])
    hc = mod.invwishart_entropy(9.0, [[c if i == j else 0.0 for j in range(3)] for i in range(3)])
    if abs((hc - h1) - 0.5 * 3 * 4 * math.log(c)) > 1e-6:
        return False
    return True
