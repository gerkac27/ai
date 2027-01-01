"""Нейра-ЛМ: свой GPT-трансформер на чистом NumPy.

Ни PyTorch, ни TensorFlow, ни загруженных весов — вся архитектура и весь
backprop написаны здесь вручную:

    эмбеддинги токенов + позиций
    ↓  N × [ LayerNorm → многоголовое самовнимание (causal) → residual
              LayerNorm → MLP (GELU, 4×) → residual ]
    LayerNorm → проекция на словарь (веса связаны с эмбеддингами)

Полный forward собирает кэш активаций, backward считает градиенты по цепному
правилу, оптимизатор — AdamW с отсечением нормы градиента.
"""
from __future__ import annotations

import json
import math

import numpy as np

DTYPE = np.float32


# ─────────────────────────────────────────────────────────────── примитивы
def layernorm_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = xc * rstd
    return xhat * g + b, (xhat, rstd, g)


def layernorm_bwd(dy, cache):
    xhat, rstd, g = cache
    dg = (dy * xhat).reshape(-1, xhat.shape[-1]).sum(0)
    db = dy.reshape(-1, xhat.shape[-1]).sum(0)
    dxhat = dy * g
    dx = rstd * (
        dxhat
        - dxhat.mean(-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(-1, keepdims=True)
    )
    return dx, dg, db


GELU_C = math.sqrt(2.0 / math.pi)
GELU_K = 0.044715


def gelu_fwd(x):
    # x*x*x вместо x**3: np.power с целым показателем на float32 в 30 раз медленнее
    t = np.tanh(GELU_C * (x + GELU_K * (x * x * x)))
    return 0.5 * x * (1.0 + t), (x, t)


def gelu_bwd(dy, cache):
    x, t = cache
    dt = GELU_C * (1.0 + 3.0 * GELU_K * (x * x)) * (1.0 - t * t)
    return dy * (0.5 * (1.0 + t) + 0.5 * x * dt)


def softmax_fwd(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    s = e / e.sum(-1, keepdims=True)
    return s, s


def softmax_bwd(dy, cache):
    s = cache
    return s * (dy - (dy * s).sum(-1, keepdims=True))


def causal_mask(T):
    return np.triu(np.full((T, T), -np.inf, dtype=DTYPE), k=1)


# ─────────────────────────────────────────────────────────────── модель
class GPT:
    def __init__(self, vocab_size: int, d_model: int = 160, n_layers: int = 4,
                 n_heads: int = 4, ctx: int = 128, seed: int = 0):
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ctx = ctx
        self.head_dim = d_model // n_heads
        C, V, F = d_model, vocab_size, 4 * d_model
        rng = np.random.default_rng(seed)

        def w(*shape, scale=None):
            scale = scale if scale is not None else 1.0 / math.sqrt(shape[0])
            return (rng.standard_normal(shape) * scale).astype(DTYPE)

        self.params: dict[str, np.ndarray] = {
            "wte": w(V, C, scale=0.02),
            "wpe": w(ctx, C, scale=0.01),
        }
        for i in range(n_layers):
            p = f"l{i}_"
            self.params |= {
                p + "ln1_g": np.ones(C, DTYPE), p + "ln1_b": np.zeros(C, DTYPE),
                p + "wqkv": w(C, 3 * C), p + "bqkv": np.zeros(3 * C, DTYPE),
                p + "wo": w(C, C, scale=1.0 / math.sqrt(C)),
                p + "bo": np.zeros(C, DTYPE),
                p + "ln2_g": np.ones(C, DTYPE), p + "ln2_b": np.zeros(C, DTYPE),
                p + "w1": w(C, F), p + "b1": np.zeros(F, DTYPE),
                p + "w2": w(F, C, scale=1.0 / math.sqrt(F)), p + "b2": np.zeros(C, DTYPE),
            }
        self.params |= {"lnf_g": np.ones(C, DTYPE), "lnf_b": np.zeros(C, DTYPE)}

    # ------------------------------------------------------------- forward
    def forward(self, idx: np.ndarray, targets: np.ndarray | None = None):
        """idx: (B,T) int32. Возвращает (loss | None, logits, cache)."""
        P = self.params
        B, T = idx.shape
        assert T <= self.ctx, "контекст длиннее модели"
        C, H, hd = self.d_model, self.n_heads, self.head_dim

        x = P["wte"][idx] + P["wpe"][:T][None, :, :]
        cache = {"idx": idx, "T": T, "layers": []}
        mask = causal_mask(T)[None, None]

        for i in range(self.n_layers):
            p = f"l{i}_"
            h, ln1c = layernorm_fwd(x, P[p + "ln1_g"], P[p + "ln1_b"])
            qkv = h @ P[p + "wqkv"] + P[p + "bqkv"]          # (B,T,3C)
            q, k, v = np.split(qkv, 3, axis=-1)
            # (B,H,T,hd)
            q = q.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(hd) + mask
            att, attc = softmax_fwd(att)
            o = att @ v                                      # (B,H,T,hd)
            o = o.transpose(0, 2, 1, 3).reshape(B, T, C)
            o_in = o.copy()
            o = o @ P[p + "wo"] + P[p + "bo"]
            x = x + o

            h2, ln2c = layernorm_fwd(x, P[p + "ln2_g"], P[p + "ln2_b"])
            pre = h2 @ P[p + "w1"] + P[p + "b1"]
            act, geluc = gelu_fwd(pre)
            mlp = act @ P[p + "w2"] + P[p + "b2"]
            x = x + mlp

            cache["layers"].append({
                "ln1": ln1c, "h": h, "q": q, "k": k, "v": v, "att": attc,
                "o_in": o_in, "ln2": ln2c, "h2": h2, "gelu": geluc, "act": act,
            })

        xf, lnfc = layernorm_fwd(x, P["lnf_g"], P["lnf_b"])
        logits = xf @ P["wte"].T                              # (B,T,V)
        cache["lnf"] = lnfc
        cache["xf"] = xf
        cache["x_final"] = x

        loss = None
        if targets is not None:
            mx = logits.max(-1, keepdims=True)
            e = np.exp(logits - mx)
            ssum = e.sum(-1, keepdims=True)
            logp = logits - mx - np.log(ssum)
            picked = np.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
            loss = float(-picked.mean(dtype=np.float64))
            cache["softmax_out"] = e / ssum
            cache["targets"] = targets
        return loss, logits, cache

    # ------------------------------------------------------------- backward
    def backward(self, cache, need_inputs: bool = False):
        P, G = self.params, {}
        idx, T = cache["idx"], cache["T"]
        B, C, H, hd = idx.shape[0], self.d_model, self.n_heads, self.head_dim

        probs = cache["softmax_out"]                              # (B,T,V)
        dlogits = probs.copy()
        n = cache["targets"].size
        bi = np.arange(B)[:, None, None]
        ti = np.arange(T)[None, :, None]
        dlogits[bi, ti, cache["targets"][..., None]] -= 1.0
        dlogits /= np.float32(n)

        xf = cache["xf"]
        G["wte"] = (dlogits.reshape(-1, self.vocab_size).T @ xf.reshape(-1, C))
        dx = dlogits @ P["wte"]
        dxf = dx
        dx, G["lnf_g"], G["lnf_b"] = layernorm_bwd(dxf, cache["lnf"])

        for i in reversed(range(self.n_layers)):
            p = f"l{i}_"
            L = cache["layers"][i]
            # ── MLP-ветка (вход = выход residual внимания)
            G[p + "w2"] = L["act"].reshape(-1, L["act"].shape[-1]).T @ dx.reshape(-1, C)
            G[p + "b2"] = dx.reshape(-1, C).sum(0)
            dact = dx @ P[p + "w2"].T
            dpre = gelu_bwd(dact, L["gelu"])
            G[p + "w1"] = L["h2"].reshape(-1, C).T @ dpre.reshape(-1, dpre.shape[-1])
            G[p + "b1"] = dpre.reshape(-1, dpre.shape[-1]).sum(0)
            dh2 = dpre @ P[p + "w1"].T
            dln2, G[p + "ln2_g"], G[p + "ln2_b"] = layernorm_bwd(dh2, L["ln2"])
            dres = dln2 + dx                                        # residual

            # ── attention-ветка
            G[p + "wo"] = L["o_in"].reshape(-1, C).T @ dres.reshape(-1, C)
            G[p + "bo"] = dres.reshape(-1, C).sum(0)
            do = dres @ P[p + "wo"].T                               # (B,T,C)
            do = do.reshape(B, T, H, hd).transpose(0, 2, 1, 3)      # (B,H,T,hd)
            datt = do @ L["v"].transpose(0, 1, 3, 2)
            dv = L["att"].transpose(0, 1, 3, 2) @ do
            datt = softmax_bwd(datt, L["att"])
            dq = (datt @ L["k"]) / math.sqrt(hd)
            dk = (datt.transpose(0, 1, 3, 2) @ L["q"]) / math.sqrt(hd)
            # обратно в (B,T,C)
            def back(t):
                return t.transpose(0, 2, 1, 3).reshape(B, T, C)
            dq, dk, dv = back(dq), back(dk), back(dv)
            dqkv = np.concatenate([dq, dk, dv], axis=-1)
            G[p + "wqkv"] = L["h"].reshape(-1, C).T @ dqkv.reshape(-1, 3 * C)
            G[p + "bqkv"] = dqkv.reshape(-1, 3 * C).sum(0)
            dh = dqkv @ P[p + "wqkv"].T
            dln1, G[p + "ln1_g"], G[p + "ln1_b"] = layernorm_bwd(dh, L["ln1"])
            dx = dln1 + dres                                        # residual

        # эмбеддинги
        dte = np.zeros_like(P["wte"])
        np.add.at(dte, idx.reshape(-1), dx.reshape(-1, C))
        G["wte"] += dte
        dpe = np.zeros_like(P["wpe"])
        dpe[:T] = dx.sum(0)
        G["wpe"] = dpe
        return G

    # ------------------------------------------------------------- генерация
    def generate(self, idx: np.ndarray, max_new: int = 120, temperature: float = 0.85,
                 top_k: int = 40, top_p: float = 0.95, repetition: float = 1.15,
                 rng: np.random.Generator | None = None, stop: list[int] | None = None,
                 banned: np.ndarray | None = None):
        """Достраивает последовательность, отдавая по одному токену (генератор)."""
        rng = rng or np.random.default_rng()
        seq = list(idx)
        stop = stop or []
        for _ in range(max_new):
            ctx_ids = np.array(seq[-self.ctx:], dtype=np.int32)[None, :]
            _, logits, _ = self.forward(ctx_ids)
            logit = logits[0, -1].astype(np.float64) / max(temperature, 1e-6)
            if banned is not None and banned.size:
                logit[banned] = -np.inf

            if repetition and repetition != 1.0 and len(seq) >= 8:
                recent = [t for t in seq[-24:]]
                for t in set(recent):
                    logit[t] -= math.log(repetition) * (recent.count(t) / 4.0)

            if top_k and top_k < logit.size:
                keep = np.argpartition(logit, -top_k)[-top_k:]
                cut = logit[keep].min()
                logit = np.where(logit < cut, -np.inf, logit)
            if top_p < 1.0:
                order = np.argsort(-logit)
                sortd = logit[order]
                probs = np.exp(sortd - sortd.max())
                probs /= probs.sum()
                cum = np.cumsum(probs)
                n_keep = int(np.searchsorted(cum, top_p) + 1)
                logit[order[n_keep:]] = -np.inf

            probs = np.exp(logit - logit.max())
            probs /= probs.sum()
            nxt = int(rng.choice(len(probs), p=probs))
            seq.append(nxt)
            yield nxt
            if nxt in stop:
                break

    # ------------------------------------------------------------- утилиты
    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def save(self, path: str, meta: dict | None = None) -> None:
        np.savez_compressed(path, **self.params)
        meta = meta or {}
        meta |= {
            "vocab_size": self.vocab_size, "d_model": self.d_model,
            "n_layers": self.n_layers, "n_heads": self.n_heads, "ctx": self.ctx,
        }
        with open(path + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "GPT":
        with open(path + ".json", encoding="utf-8") as f:
            meta = json.load(f)
        m = cls(meta["vocab_size"], meta["d_model"], meta["n_layers"],
                meta["n_heads"], meta["ctx"])
        with np.load(path) as z:
            for k in m.params:
                m.params[k] = z[k].astype(DTYPE)
        m.meta = meta
        return m


class AdamW:
    def __init__(self, params: dict, lr: float = 3e-3, betas=(0.9, 0.95),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, *betas, eps, weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, lr: float | None = None,
             clip: float = 1.0) -> float:
        self.t += 1
        lr = self.lr if lr is None else lr
        total = math.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))
        scale = min(1.0, clip / (total + 1e-9)) if clip else 1.0
        for k, p in params.items():
            g = grads[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            if self.wd and p.ndim == 2:
                p -= lr * self.wd * p
            p -= (lr * mh / (np.sqrt(vh) + self.eps)).astype(DTYPE)
        return total
