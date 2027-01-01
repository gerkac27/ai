#!/usr/bin/env python3
"""Численная проверка backprop: аналитические градиенты против конечных разниц."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neyra.console import setup_console  # noqa: E402

setup_console()

import numpy as np
from neyra.model import GPT

np.random.seed(0)
m = GPT(vocab_size=13, d_model=12, n_layers=2, n_heads=3, ctx=8, seed=1)
m.params = {k: v.astype(np.float64) for k, v in m.params.items()}
for k in ("ln1_g", "ln2_g"):
    pass
rng = np.random.default_rng(3)
idx = rng.integers(0, 13, size=(2, 8)).astype(np.int32)
tgt = rng.integers(0, 13, size=(2, 8)).astype(np.int32)

loss, _, cache = m.forward(idx, tgt)
grads = m.backward(cache)

print(f"loss = {loss:.6f}")
worst = 0.0
for name, p in m.params.items():
    flat = p.reshape(-1)
    g = grads[name].reshape(-1)
    for _ in range(6):
        j = rng.integers(0, flat.size)
        old = flat[j]
        eps = 1e-6
        flat[j] = old + eps
        lp, _, _ = m.forward(idx, tgt)
        flat[j] = old - eps
        lm, _, _ = m.forward(idx, tgt)
        flat[j] = old
        num = (lp - lm) / (2 * eps)
        ana = g[j]
        denom = max(1e-8, abs(num) + abs(ana))
        rel = abs(num - ana) / denom
        worst = max(worst, rel)
        if rel > 2e-4:
            print(f"  ✗ {name}[{j}] numeric={num:+.6e} analytic={ana:+.6e} rel={rel:.2e}")
    print(f"  {name:10s} max|g|={np.abs(g).max():.3e}")

print("ИТОГ:", "✓ градиенты верны" if worst < 2e-4 else f"✗ расхождение {worst:.2e}")
sys.exit(0 if worst < 2e-4 else 1)
