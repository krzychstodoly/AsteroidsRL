"""Agent PPO (aktor-krytyk): osobne sieci polityki pi(a|s) i wartości V(s), dwa optymalizatory Adam.

Aktualizacja jak w rl_deep.py (train_ppo) i w opisie ćwiczenia, wzory (9)-(10):
    r = exp(log pi(a|s) - log pi_old(a|s))
    L_pi = -mean(min(r*A, clip(r, 1-eps, 1+eps)*A)) - c_e * mean(H)
    L_V  = 0.5 * mean((V(s) - R)^2)          [opcjonalnie z obcięciem wartości: cfg.vf_clip]
Gradient straty polityki względem log pi jest niezerowy tylko dla próbek "nieobciętych".
"""

from __future__ import annotations

import numpy as np

from .distributions import DiagGaussian, MultiCategorical
from .nn import MLP, Adam
from .normalization import ObsNormalizer


class PPOAgent:
    def __init__(self, obs_dim: int, action_spec: dict, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.action_spec = dict(action_spec)
        if action_spec["type"] == "multidiscrete":
            self.dist = MultiCategorical(action_spec["nvec"])
        elif action_spec["type"] == "continuous":
            self.dist = DiagGaussian(action_spec["dim"], cfg["init_log_std"],
                                     action_spec.get("low", -1.0), action_spec.get("high", 1.0))
        else:
            raise ValueError(f"nieznany typ akcji {action_spec['type']!r}")

        hidden = list(cfg["hidden"])
        hidden_v = list(cfg.get("hidden_value") or hidden)
        act = cfg["activation"]
        self.pi = MLP([obs_dim, *hidden, self.dist.n_outputs], rng, act, out_gain=cfg["pi_out_gain"])
        self.vf = MLP([obs_dim, *hidden_v, 1], rng, act, out_gain=1.0)
        self.opt_pi = Adam(self.pi.params + self.dist.params, lr=cfg["lr"], clip=cfg["grad_clip"])
        self.opt_v = Adam(self.vf.params, lr=cfg["lr_value"], clip=cfg["grad_clip"])
        self.obs_norm = ObsNormalizer(obs_dim, cfg["norm_obs"], cfg["obs_clip"])

    # ------------------------------------------------------------------ działanie
    # Uwaga: act/value/update przyjmują obserwacje JUŻ znormalizowane (normalize()); do bufora trafiają
    # obserwacje znormalizowane w chwili zbierania, więc log pi_old i log pi liczone są na tym samym wejściu.
    def normalize(self, obs: np.ndarray, update: bool = False) -> np.ndarray:
        return self.obs_norm(np.asarray(obs, dtype=np.float64), update=update)

    def act(self, obs_n: np.ndarray, rng: np.random.Generator):
        """obs_n [N, obs_dim] -> (akcje do bufora, akcje dla środowiska, log_prob, V(s))."""
        out = self.pi.forward(obs_n)
        store, env_act, lp = self.dist.sample(out, rng)
        v = self.vf.forward(obs_n)[:, 0]
        return store, env_act, lp, v

    def act_deterministic(self, obs: np.ndarray) -> np.ndarray:
        """Surowa obserwacja -> akcja najbardziej prawdopodobna (ewaluacja polityki 'zachłannej')."""
        return self.dist.mode(self.pi.forward(self.normalize(obs)))

    def act_stochastic(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Surowa obserwacja -> akcja wylosowana z polityki (ewaluacja polityki stochastycznej)."""
        return self.dist.sample(self.pi.forward(self.normalize(obs)), rng)[1]

    def value(self, obs_n: np.ndarray) -> np.ndarray:
        return self.vf.forward(obs_n)[:, 0]

    def n_params(self) -> int:
        return self.pi.n_params() + self.vf.n_params() + sum(p.size for p in self.dist.params)

    def set_lr(self, frac: float):
        self.opt_pi.lr = self.cfg["lr"] * frac
        self.opt_v.lr = self.cfg["lr_value"] * frac

    # ------------------------------------------------------------------ uczenie
    def update(self, data: dict[str, np.ndarray], rng: np.random.Generator, ent_coef: float) -> dict:
        c = self.cfg
        eps_c = c["clip_eps"]
        vf_clip = c.get("vf_clip")
        O_all = data["obs"]                      # już znormalizowane
        A_all, LP0_all, V0_all = data["actions"], data["logp"], data["values"]
        RT_all = data["returns"]
        adv = data["advantages"]
        AD_all = (adv - adv.mean()) / (adv.std() + 1e-8) if c["norm_adv"] else adv
        N = len(LP0_all)
        mb_size = min(c["minibatch"], N)
        per_epoch = int(np.ceil(N / mb_size))

        kls, cfs, ents, vls, pls, head_ents, gn_pi, gn_v = [], [], [], [], [], [], [], []
        epochs_done = 0
        stopped_early = False
        for _ in range(c["n_epochs"]):
            idx = rng.permutation(N)
            for s in range(0, N, mb_size):
                mb = idx[s:s + mb_size]
                M = len(mb)
                O, A_, LP0, AD, RT, V0 = O_all[mb], A_all[mb], LP0_all[mb], AD_all[mb], RT_all[mb], V0_all[mb]

                # ---- polityka (aktor)
                out = self.pi.forward(O, keep=True)
                lp, ent, cache = self.dist.evaluate(out, A_)
                ratio = np.exp(lp - LP0)
                if eps_c is None:
                    active = np.ones(M)
                    cf = 0.0
                    surr = ratio * AD
                else:
                    active = (((AD >= 0) & (ratio < 1 + eps_c)) | ((AD < 0) & (ratio > 1 - eps_c))).astype(float)
                    cf = float(np.mean(np.abs(ratio - 1) > eps_c))
                    surr = np.minimum(ratio * AD, np.clip(ratio, 1 - eps_c, 1 + eps_c) * AD)
                dlp = -AD * ratio * active / M                      # d(L_pi)/d(log pi)
                dout, extra = self.dist.backward(dlp, ent_coef, M, cache)
                self.opt_pi.step(self.pi.backward(dout) + extra)
                gn_pi.append(self.opt_pi.last_grad_norm)

                # ---- krytyk
                Vp = self.vf.forward(O, keep=True)[:, 0]
                if vf_clip is None:
                    dv = (Vp - RT) / M
                    vloss = 0.5 * np.mean((Vp - RT) ** 2)
                else:
                    Vc = V0 + np.clip(Vp - V0, -vf_clip, vf_clip)
                    l1, l2 = (Vp - RT) ** 2, (Vc - RT) ** 2
                    use_unclipped = (l1 >= l2) | (np.abs(Vp - V0) <= vf_clip)
                    dv = np.where(use_unclipped, Vp - RT, 0.0) / M
                    vloss = 0.5 * np.mean(np.maximum(l1, l2))
                self.opt_v.step(self.vf.backward(dv[:, None]))
                gn_v.append(self.opt_v.last_grad_norm)

                kls.append(float(np.mean((ratio - 1) - np.log(ratio))))
                cfs.append(cf)
                ents.append(float(ent.mean()))
                head_ents.append(cache["head_entropy"])
                vls.append(float(vloss))
                pls.append(float(-np.mean(surr)))
            epochs_done += 1
            if c["target_kl"] is not None and np.mean(kls[-per_epoch:]) > 1.5 * c["target_kl"]:
                stopped_early = True
                break

        vpred = self.value(data["obs"])
        ev = 1.0 - np.var(RT_all - vpred) / (np.var(RT_all) + 1e-8)
        out = dict(kl=float(np.mean(kls)), clipfrac=float(np.mean(cfs)), entropy=float(np.mean(ents)),
                   ev=float(ev), vloss=float(np.mean(vls)), ploss=float(np.mean(pls)),
                   grad_norm_pi=float(np.mean(gn_pi)), grad_norm_v=float(np.mean(gn_v)),
                   epochs=epochs_done, early_stop=int(stopped_early),
                   adv_mean=float(adv.mean()), adv_std=float(adv.std()),
                   value_mean=float(V0_all.mean()), return_mean=float(RT_all.mean()))
        he = np.mean(np.array(head_ents), axis=0)
        for h, e in enumerate(np.atleast_1d(he)):
            out[f"entropy_h{h}"] = float(e)
        if isinstance(self.dist, DiagGaussian):
            out["std"] = float(np.exp(self.dist.log_std).mean())
        return out

    # ------------------------------------------------------------------ zapis / odczyt
    def state_dict(self) -> dict[str, np.ndarray]:
        st = {}
        st.update(self.pi.state_dict("pi"))
        st.update(self.vf.state_dict("vf"))
        st.update(self.dist.state_dict())
        st.update(self.opt_pi.state_dict("opt_pi"))
        st.update(self.opt_v.state_dict("opt_v"))
        st.update(self.obs_norm.state_dict())
        return st

    def load_state_dict(self, st: dict[str, np.ndarray], load_optimizer: bool = True):
        self.pi.load_state_dict(st, "pi")
        self.vf.load_state_dict(st, "vf")
        self.dist.load_state_dict(st)
        self.obs_norm.load_state_dict(st)
        if load_optimizer and "opt_pi.t" in st:
            self.opt_pi.load_state_dict(st, "opt_pi")
            self.opt_v.load_state_dict(st, "opt_v")
