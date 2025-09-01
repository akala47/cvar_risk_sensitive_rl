# cvar_drln_option.py
# Distributional RL for CVaR-optimized policy on American Put exercising
# Implements Algorithms from the following paper:
# "Distributional Reinforcement Learning for Risk-Sensitive Policies"
# by Shiau Hong Lim and Ilyas Malik
#
# Requirements :  Python 3.12+, PyTorch, NumPy


from dataclasses import dataclass
import math
import random
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


@dataclass
class GBMConfig:
    mu: float = 0.05          # drift
    sigma: float = 0.20       # annualized vol
    dt: float = 1/252         # daily step
    s0: float = 100.0         # initial price
    seed: int = 123

@dataclass
class AmericanPutConfig:
    K: float = 100.0          # strike
    horizon: int = 100        # steps until maturity
    discount_gamma: float = 0.999  # to emulate short risk-free rate

class AmericanPutEnv:
    """
    State: [normalized_price, time_to_maturity_fraction]
    Actions: 0=HOLD, 1=EXERCISE
    Reward: if EXERCISE -> payoff=max(K-S,0) and episode terminates; else 0.
    At maturity, forced exercise with payoff.
    Prices evolve by GBM.
    """
    def __init__(self, gbm: GBMConfig, opt: AmericanPutConfig):
        self.gbm = gbm
        self.opt = opt
        self.rng = np.random.default_rng(self.gbm.seed)
        self.reset()

    def _gbm_step(self, s: float) -> float:
        # GBM: dS/S = mu dt + sigma sqrt(dt) * Z
        z = self.rng.normal()
        s_next = s * math.exp((self.gbm.mu - 0.5*self.gbm.sigma**2)*self.gbm.dt +
                              self.gbm.sigma*math.sqrt(self.gbm.dt)*z)
        return s_next

    def reset(self):
        self.t = 0
        self.s = float(self.gbm.s0)
        # normalized state is relative to K so scale invariance is nicer
        return self._obs()

    def _obs(self):
        time_frac = 1.0 - self.t / self.opt.horizon
        return np.array([self.s / self.opt.K, time_frac], dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        done = False
        reward = 0.0

        if action == 1:
            # exercise immediately
            reward = max(self.opt.K - self.s, 0.0)
            done = True
        else:
            # hold: move time and price; reward 0
            self.t += 1
            if self.t >= self.opt.horizon:
                # maturity: forced exercise
                reward = max(self.opt.K - self.s, 0.0)
                done = True
            else:
                self.s = self._gbm_step(self.s)

        obs = self._obs() if not done else np.zeros(2, dtype=np.float32)
        return obs, reward, done, {}

class QuantileQ(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, n_quantiles: int = 100):
        super().__init__()
        self.n_actions = n_actions
        self.n_quantiles = n_quantiles
        h = 128
        self.net = nn.Sequential(
            nn.Linear(state_dim, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, n_actions * n_quantiles)
        )

        # fixed quantile levels (midpoints)
        self.register_buffer(
            "taus",
            torch.tensor([(i + 0.5) / n_quantiles for i in range(n_quantiles)],
                         dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Return shape: [B, A, N]
        out = self.net(x)
        B = out.shape[0]
        out = out.view(B, self.n_actions, self.n_quantiles)
        return out  # θ(x,a,i) per paper

    def quantiles(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # x: [B, D], a: [B] int -> returns [B, N]
        q = self.forward(x)  # [B, A, N]
        idx = a.view(-1, 1, 1).expand(-1, 1, self.n_quantiles)
        return q.gather(1, idx).squeeze(1)


class Replay:
    def __init__(self, capacity: int = 200_000):
        self.capacity = capacity
        self.buf = []
        self.pos = 0

    def push(self, x, s, a, r, xn, done):
        data = (x.copy(), float(s), int(a), float(r), xn.copy(), bool(done))
        if len(self.buf) < self.capacity:
            self.buf.append(data)
        else:
            self.buf[self.pos] = data
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        x, s, a, r, xn, d = map(np.array, zip(*batch))
        return (np.stack(x), s, a, r, np.stack(xn), d)

    def __len__(self):
        return len(self.buf)



def cvar_from_quantiles(quantiles: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Compute C_alpha for each distribution given its quantiles (unweighted midpoints).
    quantiles: [..., N]
    """
    N = quantiles.shape[-1]
    k = max(1, int(math.ceil(alpha * N)))
    sorted_q, _ = torch.sort(quantiles, dim=-1)  # conservative tail avg
    tail = sorted_q[..., :k]
    return tail.mean(dim=-1)

def q_alpha_from_quantiles(quantiles: torch.Tensor, alpha: float) -> torch.Tensor:
    N = quantiles.shape[-1]
    k = max(1, int(math.ceil(alpha * N))) - 1
    sorted_q, _ = torch.sort(quantiles, dim=-1)
    return sorted_q[..., k]

def W_value(quantiles: torch.Tensor, s_threshold: torch.Tensor) -> torch.Tensor:
    """
    W_U(x, s, a) = E[ -(s - Z)^+ ] via sample average on quantiles.
    quantiles: [B, N]; s_threshold: [B]
    """
    s = s_threshold.view(-1, 1)
    loss_part = torch.clamp(s - quantiles, min=0.0)  # (s - z)+
    return -loss_part.mean(dim=1)  # average over N

# ---------------------------
# Training (Algorithm 2)
# ---------------------------

@dataclass
class TrainCfg:
    alpha: float = 0.25
    gamma: float = 0.999
    n_quantiles: int = 100
    batch_size: int = 256
    lr: float = 2e-4
    steps: int = 60_000
    start_after: int = 2_000
    target_update: int = 1_000
    epsilon_start: float = 0.2
    epsilon_final: float = 0.05
    epsilon_decay: int = 30_000
    eval_every: int = 5_000
    device: str = "cpu"

def epsilon_schedule(step: int, cfg: TrainCfg):
    eps = cfg.epsilon_final + (cfg.epsilon_start - cfg.epsilon_final) * \
          math.exp(-step / cfg.epsilon_decay)
    return max(cfg.epsilon_final, eps)

def choose_action_algorithm1(
    net: QuantileQ, x: np.ndarray, alpha: float, epsilon: float, device: str
):
    """
    Algorithm 1 (init): choose a0 by maximizing CVaR of U(x, a).
    With epsilon-exploration.
    Returns (a0, s0) where s0 = q_alpha(U(x, a0)).
    """
    if random.random() < epsilon:
        a0 = random.randint(0, net.n_actions - 1)
        with torch.no_grad():
            q = net.forward(torch.tensor(x[None], dtype=torch.float32, device=device))
            qa = q[:, a0, :].squeeze(0)
            s0 = q_alpha_from_quantiles(qa, alpha).item()
        return a0, s0

    with torch.no_grad():
        q = net.forward(torch.tensor(x[None], dtype=torch.float32, device=device))  # [1,A,N]
        qa = q.squeeze(0)  # [A, N]
        cvars = cvar_from_quantiles(qa, alpha)  # [A]
        a0 = int(torch.argmax(cvars).item())
        s0 = q_alpha_from_quantiles(qa[a0, :], alpha).item()
        return a0, s0

def choose_action_continuation(
    net: QuantileQ, x: np.ndarray, s: float, epsilon: float, device: str
):
    """
    Algorithm 1 (loop): choose a by maximizing W_U(x, s, a).
    With epsilon-exploration.
    """
    if random.random() < epsilon:
        return random.randint(0, net.n_actions - 1)

    with torch.no_grad():
        q = net.forward(torch.tensor(x[None], dtype=torch.float32, device=device)).squeeze(0)  # [A,N]
        s_t = torch.tensor([s], dtype=torch.float32, device=device).expand(net.n_actions)
        W_vals = []
        for a in range(net.n_actions):
            W_vals.append(W_value(q[a, :].unsqueeze(0), s_t[a].unsqueeze(0)))
        W_vals = torch.stack(W_vals)  # [A]
        return int(torch.argmax(W_vals).item())

def train(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # --- configs ---
    env = AmericanPutEnv(GBMConfig(), AmericanPutConfig())
    cfg = TrainCfg(gamma=env.opt.discount_gamma, device="cuda" if torch.cuda.is_available() else "cpu")

    # --- nets ---
    state_dim = 2
    n_actions = 2
    net = QuantileQ(state_dim, n_actions, cfg.n_quantiles).to(cfg.device)
    tgt = QuantileQ(state_dim, n_actions, cfg.n_quantiles).to(cfg.device)
    tgt.load_state_dict(net.state_dict())
    opt = optim.Adam(net.parameters(), lr=cfg.lr)
    replay = Replay(200_000)

    huber_kappa = 1.0

    def quantile_huber_loss(delta, tau):
        # per QR-DQN (Dabney et al., 2018), ρ_τ^κ
        abs_delta = torch.abs(delta)
        huber = torch.where(abs_delta <= huber_kappa,
                            0.5 * delta ** 2,
                            huber_kappa * (abs_delta - 0.5 * huber_kappa))
        # quantile weighting
        return torch.abs(tau - (delta.detach() < 0).float()) * huber

    def learn_step():
        if len(replay) < cfg.start_after:
            return

        x, s, a, r, xn, d = replay.sample(cfg.batch_size)
        x = torch.tensor(x, dtype=torch.float32, device=cfg.device)
        s = torch.tensor(s, dtype=torch.float32, device=cfg.device)
        a = torch.tensor(a, dtype=torch.long, device=cfg.device)
        r = torch.tensor(r, dtype=torch.float32, device=cfg.device)
        xn = torch.tensor(xn, dtype=torch.float32, device=cfg.device)
        done = torch.tensor(d, dtype=torch.float32, device=cfg.device)

        # --- Algorithm 2: target action selection a'_k = argmax_a' W_{θ'}(x', (s - r)/γ, a') ---
        with torch.no_grad():
            q_next = tgt.forward(xn)  # [B, A, N]
            s_next = (s - r) / cfg.gamma  # per paper's s <- s - r / gamma
            # Compute W for each next action
            B, A, N = q_next.shape
            W_vals = []
            for a_prime in range(A):
                W_vals.append(W_value(q_next[:, a_prime, :], s_next))
            W_all = torch.stack(W_vals, dim=1)  # [B, A]
            a_prime = torch.argmax(W_all, dim=1)  # [B]

            # Build target quantiles: r + gamma * θ'(x', a')
            theta_next = q_next[torch.arange(B), a_prime, :]  # [B, N]
            target = r.view(-1, 1) + (1.0 - done.view(-1, 1)) * cfg.gamma * theta_next  # [B, N]

        # Current chosen action quantiles θ(x,a)
        theta = net.quantiles(x, a)  # [B, N]
        # Pairwise quantile regression loss
        taus = net.taus.to(cfg.device)  # [N]
        u = target.unsqueeze(1) - theta.unsqueeze(2)  # [B, N, N]  (j over target, i over current)
        loss = quantile_huber_loss(u, taus.view(1, -1, 1))
        loss = loss.mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()

    # --- data collection and training loop (Algorithm 1) ---
    episode_returns = []
    s_step = 0
    x = env.reset()

    # initialize via Algorithm 1 steps 2-3 (a0 & s0)
    eps = epsilon_schedule(0, cfg)
    a, s_cvar = choose_action_algorithm1(net, x, cfg.alpha, eps, cfg.device)

    for step in range(1, cfg.steps + 1):
        eps = epsilon_schedule(step, cfg)
        # interact
        xn, r, done, _ = env.step(a)
        replay.push(x, s_cvar, a, r, xn, done)

        # update s per paper: s <- s - r / gamma, then choose next a by argmax W
        if done:
            episode_returns.append(r)  # only terminal reward exists in this env
            x = env.reset()
            # re-init Algorithm 1 at new episode
            a, s_cvar = choose_action_algorithm1(net, x, cfg.alpha, eps, cfg.device)
        else:
            s_cvar = (s_cvar - r) / cfg.gamma
            x = xn
            a = choose_action_continuation(net, x, s_cvar, eps, cfg.device)

        learn_step()

        if step % cfg.target_update == 0:
            tgt.load_state_dict(net.state_dict())

        if step % cfg.eval_every == 0 and len(episode_returns) > 20:
            eval_cvar = np.mean(sorted(episode_returns)[:max(1, int(cfg.alpha * len(episode_returns)))])
            print(f"[step {step}] recent episodes={len(episode_returns)}, "
                  f"alpha={cfg.alpha:.2f} CVaR≈{eval_cvar:.4f}, eps={eps:.3f}")
            episode_returns = []

    # Save model
    torch.save(net.state_dict(), "cvar_qr_dqn_american_put.pt")
    print("Saved model to cvar_qr_dqn_american_put.pt")




def evaluate_policy(alpha: float = 0.25, episodes: int = 200, model_path: str = "cvar_qr_dqn_american_put.pt"):
    env = AmericanPutEnv(GBMConfig(), AmericanPutConfig())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = QuantileQ(2, 2, 100).to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()

    returns: List[float] = []
    with torch.no_grad():
        for _ in range(episodes):
            x = env.reset()
            # Algorithm 1: init action by CVaR (greedy)
            a, s = choose_action_algorithm1(net, x, alpha, epsilon=0.0, device=device)
            G = 0.0
            disc = 1.0
            while True:
                xn, r, done, _ = env.step(a)
                G += disc * r
                if done:
                    break
                disc *= env.opt.discount_gamma
                s = (s - r) / env.opt.discount_gamma
                x = xn
                a = choose_action_continuation(net, x, s, epsilon=0.0, device=device)
            returns.append(G)

    returns = np.array(returns, dtype=np.float32)
    N = len(returns)
    k = max(1, int(math.ceil(alpha * N)))
    cvar = returns[np.argsort(returns)[:k]].mean()
    print(f"Evaluation over {episodes} episodes: alpha={alpha} CVaR={cvar:.4f}, "
          f"mean={returns.mean():.4f}, min={returns.min():.4f}, max={returns.max():.4f}")

if __name__ == "__main__":
    # Train, then evaluate:
    # train(seed=0)
    # evaluate_policy(alpha=0.25, episodes=300)
