"""Testy poprawności (bez gry): python tests/test_ppo.py   (albo python -m pytest tests)

1. Gradienty liczone ręcznie (MLP, rozkład wielokategoryczny, gaussowski, strata PPO z obcięciem
   i entropią) zgadzają się z różnicami skończonymi.
2. GAE: lambda = 1 daje zwrot Monte Carlo minus V, lambda = 0 - jednokrokowy błąd TD.
3. Checkpoint: zapis i odczyt daje identyczne decyzje.
4. Krótkie uczenie na CartPole z laboratorium osiąga zwrot bliski 200.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppo.agent import PPOAgent  # noqa: E402
from ppo.buffer import RolloutBuffer  # noqa: E402
from ppo.config import resolve  # noqa: E402
from ppo.distributions import DiagGaussian, MultiCategorical  # noqa: E402
from ppo.nn import MLP  # noqa: E402
from ppo.trainer import load_checkpoint, save_checkpoint, train  # noqa: E402


def _num_grad(f, p, eps=1e-6):
    g = np.zeros_like(p)
    it = np.nditer(p, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = p[i]
        p[i] = old + eps
        a = f()
        p[i] = old - eps
        b = f()
        p[i] = old
        g[i] = (a - b) / (2 * eps)
    return g


def _ppo_loss_and_grads(dist, net, O, A, LP0, AD, eps_c, ent_coef):
    M = len(O)
    out = net.forward(O, keep=True)
    lp, ent, cache = dist.evaluate(out, A)
    ratio = np.exp(lp - LP0)
    surr = np.minimum(ratio * AD, np.clip(ratio, 1 - eps_c, 1 + eps_c) * AD)
    loss = -np.mean(surr) - ent_coef * np.mean(ent)
    active = (((AD >= 0) & (ratio < 1 + eps_c)) | ((AD < 0) & (ratio > 1 - eps_c))).astype(float)
    dlp = -AD * ratio * active / M
    dout, extra = dist.backward(dlp, ent_coef, M, cache)
    return loss, net.backward(dout) + extra


def test_gradients():
    rng = np.random.default_rng(0)
    for dist in (MultiCategorical([3, 3, 2]), MultiCategorical([4]), DiagGaussian(2, -0.3)):
        net = MLP([5, 7, dist.n_outputs], rng, "tanh", out_gain=0.5)
        M = 16
        O = rng.normal(size=(M, 5))
        out0 = net.forward(O)
        A, _, LP0 = dist.sample(out0, rng)
        LP0 = LP0 + rng.normal(0, 0.05, M)          # stara polityka nieco inna niż bieżąca
        AD = rng.normal(size=M)
        params = net.params + dist.params

        def loss_only():
            return _ppo_loss_and_grads(dist, net, O, A, LP0, AD, 0.2, 0.05)[0]

        _, grads = _ppo_loss_and_grads(dist, net, O, A, LP0, AD, 0.2, 0.05)
        for p, g in zip(params, grads):
            ng = _num_grad(loss_only, p)
            err = np.max(np.abs(ng - g)) / (np.max(np.abs(ng)) + 1e-8)
            assert err < 1e-4, f"{type(dist).__name__}: błąd gradientu {err:.2e}"
    # krytyk: 0.5*mean((V-R)^2)
    net = MLP([4, 6, 1], rng, "relu")
    O, R = rng.normal(size=(10, 4)), rng.normal(size=10)

    def vloss():
        return 0.5 * np.mean((net.forward(O)[:, 0] - R) ** 2)

    V = net.forward(O, keep=True)[:, 0]
    grads = net.backward(((V - R) / len(R))[:, None])
    for p, g in zip(net.params, grads):
        ng = _num_grad(vloss, p)
        assert np.allclose(ng, g, atol=1e-6), "błąd gradientu krytyka"
    print("gradienty: OK")


def test_gae():
    T, gamma = 6, 0.9
    buf = RolloutBuffer(T, 1, 1, 1)
    rng = np.random.default_rng(1)
    r = rng.normal(size=T)
    v = rng.normal(size=T)
    d = np.array([0, 0, 1, 0, 0, 0], float)
    for t in range(T):
        buf.add([[0.0]], [[0]], [0.0], [v[t]], [r[t]], [d[t]])
    last_v = np.array([0.7])
    buf.compute_gae(last_v, gamma, 1.0)
    # lambda=1: zwrot MC (z bootstrapem na końcu rolloutu) minus V
    G = np.zeros(T)
    nxt = last_v[0]
    for t in range(T - 1, -1, -1):
        nxt = r[t] + gamma * nxt * (1 - d[t])
        G[t] = nxt
    assert np.allclose(buf.advantages[:, 0], G - v)
    buf.compute_gae(last_v, gamma, 0.0)
    nv = np.append(v[1:], last_v)
    assert np.allclose(buf.advantages[:, 0], r + gamma * nv * (1 - d) - v)
    print("GAE: OK")


def test_checkpoint():
    rng = np.random.default_rng(2)
    spec = resolve(dict(env="cartpole", cfg=dict(norm_obs=True)))
    agent = PPOAgent(4, {"type": "multidiscrete", "nvec": [2]}, spec["cfg"], rng)
    agent.normalize(rng.normal(size=(50, 4)), update=True)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.npz"
        save_checkpoint(p, agent, spec, 0, 3, 100)
        agent2, meta, _ = load_checkpoint(p)
    O = rng.normal(size=(20, 4))
    assert np.array_equal(agent.act_deterministic(O), agent2.act_deterministic(O))
    assert meta["update"] == 3 and meta["step"] == 100
    print("checkpoint: OK")


def test_cartpole(steps=30_000):
    spec = dict(env="cartpole", env_kw=dict(max_steps=200), run=dict(thr=195, eval_episodes=10))
    r = train(spec, seed=0, steps=steps, verbose=False)
    print(f"CartPole PPO ({steps} kroków): zwrot końcowy {r['final']:.1f}, ewaluacja {r['eval']:.1f}, "
          f"kroki do progu {r['solved_step']}, {r['wall_time']:.1f} s")
    assert r["eval"] >= 150, "PPO nie nauczyło się CartPole"


if __name__ == "__main__":
    test_gradients()
    test_gae()
    test_checkpoint()
    test_cartpole()
    print("Wszystkie testy przeszły.")
