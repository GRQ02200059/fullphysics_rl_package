from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from export_expert_trajectories import build_transition_rows, params_from_episode_frame
    from generate_rl_episodes import build_episode_params, params_to_rows
    from model_dc_h2 import BASE_DIR, Params, build_model, load_params_from_csv, solve_model
    from rl_env import DCH2RLEnv
except ModuleNotFoundError:
    from .export_expert_trajectories import build_transition_rows, params_from_episode_frame
    from .generate_rl_episodes import build_episode_params, params_to_rows
    from .model_dc_h2 import BASE_DIR, Params, build_model, load_params_from_csv, solve_model
    from .rl_env import DCH2RLEnv

ACTION_NAMES = [
    "action_load_flex",
    "action_green_buy_ratio",
    "action_fc_ratio",
    "action_hp_ratio",
    "action_el_ratio",
    "action_cold_signal",
    "action_hot_signal",
    "action_h2_loc_signal",
    "action_trip_signal",
]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class Transition:
    obs: np.ndarray
    action: np.ndarray
    reward: float
    next_obs: np.ndarray
    done: bool
    episode_id: int
    step: int


class ScenarioLibrary:
    def __init__(self, scenario_csv: Path, dataset_csv: Path):
        self.scenario_csv = Path(scenario_csv)
        self.dataset_csv = Path(dataset_csv)
        self.scenario_df = pd.read_csv(self.scenario_csv)
        self.base_params = load_params_from_csv(str(self.dataset_csv))
        self.episode_ids = sorted(self.scenario_df["episode_id"].unique().tolist())
        self._params_cache: dict[int, Params] = {}

    def get_episode_frame(self, episode_id: int) -> pd.DataFrame:
        frame = self.scenario_df[self.scenario_df["episode_id"] == episode_id].copy()
        return frame.sort_values("hour").reset_index(drop=True)

    def get_params(self, episode_id: int) -> Params:
        if episode_id not in self._params_cache:
            frame = self.get_episode_frame(episode_id)
            self._params_cache[episode_id] = params_from_episode_frame(self.base_params, frame)
        return Params(**asdict(self._params_cache[episode_id]))


class ScenarioSamplerEnv:
    def __init__(self, library: ScenarioLibrary, episode_ids: list[int], sample_mode: str, seed: int):
        if not episode_ids:
            raise ValueError("episode_ids must not be empty.")
        self.library = library
        self.episode_ids = episode_ids
        self.sample_mode = sample_mode
        self.rng = np.random.default_rng(seed)
        self.cursor = 0
        self.current_episode_id: int | None = None
        self.env = DCH2RLEnv(params=self.library.get_params(self.episode_ids[0]))

    @property
    def obs_dim(self) -> int:
        return self.env.obs_dim

    @property
    def action_dim(self) -> int:
        return self.env.action_dim

    def _next_episode_id(self) -> int:
        if self.sample_mode == "random":
            return int(self.rng.choice(self.episode_ids))
        episode_id = self.episode_ids[self.cursor % len(self.episode_ids)]
        self.cursor += 1
        return int(episode_id)

    def reset(self, seed: int | None = None, episode_id: int | None = None):
        episode_id = self._next_episode_id() if episode_id is None else int(episode_id)
        self.current_episode_id = episode_id
        self.env.set_params(self.library.get_params(episode_id))
        obs, info = self.env.reset(seed=seed)
        info = dict(info)
        info["episode_id"] = episode_id
        return obs, info

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info["episode_id"] = self.current_episode_id
        return obs, reward, terminated, truncated, info


class RunningNormalizer:
    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim = dim
        self.eps = eps
        self.count = 0.0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def update_batch(self, values: np.ndarray) -> None:
        batch = np.asarray(values, dtype=np.float64).reshape(-1, self.dim)
        for row in batch:
            self.count += 1.0
            delta = row - self.mean
            self.mean += delta / self.count
            delta2 = row - self.mean
            self.m2 += delta * delta2

    @property
    def std(self) -> np.ndarray:
        if self.count <= 1:
            return np.ones(self.dim, dtype=np.float64)
        var = self.m2 / max(1.0, self.count - 1.0)
        return np.sqrt(np.clip(var, self.eps, None))

    def normalize(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float32) - self.mean.astype(np.float32)) / self.std.astype(np.float32)


class ReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, capacity: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs: np.ndarray, action: np.ndarray, reward: float, next_obs: np.ndarray, done: bool) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            "actions": torch.as_tensor(self.actions[idx], dtype=torch.float32, device=device),
            "rewards": torch.as_tensor(self.rewards[idx], dtype=torch.float32, device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            "dones": torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device),
        }


class MLP(nn.Module):
    def __init__(self, dims: list[int], output_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = dims[0]
        for hidden_dim in dims[1:]:
            layers.extend([nn.Linear(last_dim, hidden_dim), nn.ReLU()])
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: tuple[int, int] = (256, 256)):
        super().__init__()
        self.backbone = MLP([obs_dim, *hidden_dims], hidden_dims[-1])
        self.mean_head = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std_head = nn.Linear(hidden_dims[-1], action_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(obs)
        mean = self.mean_head(hidden)
        log_std = self.log_std_head(hidden).clamp(-5.0, 2.0)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(obs)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        raw_action = normal.rsample()
        squashed = torch.tanh(raw_action)
        log_prob = normal.log_prob(raw_action) - torch.log(1.0 - squashed.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=1, keepdim=True)
        mean_action = torch.tanh(mean)
        return squashed, log_prob, mean_action


class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: tuple[int, int] = (256, 256)):
        super().__init__()
        self.net = MLP([obs_dim + action_dim, *hidden_dims], 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=1))


class SACAgent:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        device: torch.device,
        gamma: float,
        tau: float,
        lr: float,
        target_entropy: float | None = None,
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.target_entropy = target_entropy if target_entropy is not None else -float(action_dim)

        self.actor = GaussianActor(obs_dim, action_dim).to(device)
        self.critic1 = Critic(obs_dim, action_dim).to(device)
        self.critic2 = Critic(obs_dim, action_dim).to(device)
        self.target_critic1 = Critic(obs_dim, action_dim).to(device)
        self.target_critic2 = Critic(obs_dim, action_dim).to(device)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic1_optim = torch.optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_optim = torch.optim.Adam(self.critic2.parameters(), lr=lr)
        self.log_alpha = torch.tensor(np.log(0.1), dtype=torch.float32, device=device, requires_grad=True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, obs: np.ndarray, normalizer: RunningNormalizer, deterministic: bool) -> np.ndarray:
        obs_norm = normalizer.normalize(np.asarray(obs, dtype=np.float32)[None, :])
        obs_tensor = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            if deterministic:
                _, _, mean_action = self.actor.sample(obs_tensor)
                action = mean_action[0]
            else:
                action, _, _ = self.actor.sample(obs_tensor)
                action = action[0]
        return action.cpu().numpy().astype(np.float32)

    def pretrain_behavior(
        self,
        obs_batch: np.ndarray,
        action_batch: np.ndarray,
        normalizer: RunningNormalizer,
        epochs: int,
        batch_size: int,
    ) -> list[dict]:
        history = []
        if epochs <= 0 or len(obs_batch) == 0:
            return history
        obs_norm = normalizer.normalize(obs_batch)
        dataset_size = len(obs_norm)
        for epoch in range(1, epochs + 1):
            order = np.random.permutation(dataset_size)
            losses = []
            for start in range(0, dataset_size, batch_size):
                idx = order[start:start + batch_size]
                obs_tensor = torch.as_tensor(obs_norm[idx], dtype=torch.float32, device=self.device)
                target_tensor = torch.as_tensor(action_batch[idx], dtype=torch.float32, device=self.device)
                _, _, mean_action = self.actor.sample(obs_tensor)
                loss = F.mse_loss(mean_action, target_tensor)
                self.actor_optim.zero_grad()
                loss.backward()
                self.actor_optim.step()
                losses.append(float(loss.item()))
            history.append({"epoch": epoch, "bc_loss": float(np.mean(losses))})
        return history

    def update(
        self,
        batch: dict[str, torch.Tensor],
        normalizer: RunningNormalizer,
        expert_batch: tuple[np.ndarray, np.ndarray] | None = None,
        bc_coef: float = 0.0,
    ) -> dict[str, float]:
        obs = torch.as_tensor(normalizer.normalize(batch["obs"].cpu().numpy()), dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(normalizer.normalize(batch["next_obs"].cpu().numpy()), dtype=torch.float32, device=self.device)
        actions = batch["actions"]
        rewards = batch["rewards"]
        dones = batch["dones"]

        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample(next_obs)
            next_q1 = self.target_critic1(next_obs, next_actions)
            next_q2 = self.target_critic2(next_obs, next_actions)
            next_q = torch.min(next_q1, next_q2) - self.alpha.detach() * next_log_prob
            target_q = rewards + (1.0 - dones) * self.gamma * next_q

        current_q1 = self.critic1(obs, actions)
        current_q2 = self.critic2(obs, actions)
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)

        self.critic1_optim.zero_grad()
        critic1_loss.backward()
        self.critic1_optim.step()

        self.critic2_optim.zero_grad()
        critic2_loss.backward()
        self.critic2_optim.step()

        sampled_action, log_prob, _ = self.actor.sample(obs)
        q1_pi = self.critic1(obs, sampled_action)
        q2_pi = self.critic2(obs, sampled_action)
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss_rl = (self.alpha.detach() * log_prob - min_q_pi).mean()

        bc_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        if expert_batch is not None and bc_coef > 0.0:
            expert_obs_batch, expert_action_batch = expert_batch
            expert_obs_norm = normalizer.normalize(expert_obs_batch)
            expert_obs_tensor = torch.as_tensor(expert_obs_norm, dtype=torch.float32, device=self.device)
            expert_action_tensor = torch.as_tensor(expert_action_batch, dtype=torch.float32, device=self.device)
            _, _, expert_mean_action = self.actor.sample(expert_obs_tensor)
            bc_loss = F.mse_loss(expert_mean_action, expert_action_tensor)

        actor_loss = actor_loss_rl + bc_coef * bc_loss

        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        with torch.no_grad():
            for target_param, param in zip(self.target_critic1.parameters(), self.critic1.parameters()):
                target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)
            for target_param, param in zip(self.target_critic2.parameters(), self.critic2.parameters()):
                target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)

        return {
            "critic1_loss": float(critic1_loss.item()),
            "critic2_loss": float(critic2_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "actor_loss_rl": float(actor_loss_rl.item()),
            "bc_loss": float(bc_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(self.alpha.item()),
            "q_mean": float(min_q_pi.mean().item()),
            "log_prob": float(log_prob.mean().item()),
        }

    def save(self, path: Path, normalizer: RunningNormalizer, metadata: dict) -> None:
        payload = {
            "agent_state": self.get_state(),
            "normalizer": {
                "count": normalizer.count,
                "mean": normalizer.mean.tolist(),
                "std": normalizer.std.tolist(),
            },
            "metadata": metadata,
        }
        torch.save(payload, path)

    def get_state(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "log_alpha": float(self.log_alpha.detach().cpu().item()),
        }

    def load_state(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic1.load_state_dict(state["critic1"])
        self.critic2.load_state_dict(state["critic2"])
        self.target_critic1.load_state_dict(state["target_critic1"])
        self.target_critic2.load_state_dict(state["target_critic2"])
        self.log_alpha = torch.tensor(float(state["log_alpha"]), dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=self.alpha_optim.param_groups[0]["lr"])


def generate_scenarios(output_csv: Path, dataset_csv: Path, episodes: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    base = load_params_from_csv(str(dataset_csv))
    rows = []
    for episode_id in range(episodes):
        episode_params, meta = build_episode_params(base, rng)
        rows.extend(params_to_rows(episode_id, episode_params, meta))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    return output_csv


def export_experts(
    output_csv: Path,
    dataset_csv: Path,
    scenario_csv: Path,
    solver_name: str | None,
) -> Path:
    scenario_df = pd.read_csv(scenario_csv)
    base = load_params_from_csv(str(dataset_csv))
    rows = []
    for episode_id in sorted(scenario_df["episode_id"].unique().tolist()):
        frame = scenario_df[scenario_df["episode_id"] == episode_id].copy()
        params = params_from_episode_frame(base, frame)
        model = build_model(params)
        result = solve_model(model, solver_name=solver_name, tee=False)
        status = str(result.solver.status).lower()
        termination = str(result.solver.termination_condition).lower()
        if status != "ok" or termination != "optimal":
            print(f"skip_episode={episode_id} status={status} termination={termination}", flush=True)
            continue
        rows.extend(build_transition_rows(int(episode_id), model, params))
        print(f"exported_episode={episode_id}", flush=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    return output_csv


def split_episode_ids(episode_ids: list[int], seed: int, train_ratio: float, val_ratio: float) -> dict[str, list[int]]:
    ids = episode_ids.copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    total = len(ids)
    train_count = max(1, int(round(total * train_ratio)))
    val_count = max(1, int(round(total * val_ratio))) if total >= 3 else max(0, total - train_count - 1)
    if train_count + val_count >= total:
        val_count = max(1, total - train_count - 1) if total >= 3 else max(0, total - train_count)
    test_count = max(1, total - train_count - val_count) if total >= 3 else max(0, total - train_count - val_count)
    if train_count + val_count + test_count > total:
        overflow = train_count + val_count + test_count - total
        train_count = max(1, train_count - overflow)
    train_ids = ids[:train_count]
    val_ids = ids[train_count:train_count + val_count]
    test_ids = ids[train_count + val_count:train_count + val_count + test_count]
    if not val_ids:
        val_ids = train_ids[-1:]
    if not test_ids:
        test_ids = val_ids[-1:]
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def expert_row_to_action(row: pd.Series, params: Params) -> np.ndarray:
    action = np.zeros(9, dtype=np.float32)
    action[0] = np.clip(2.0 * float(row["action_L_exec_flex"]) / max(1e-6, params.L_exec_max) - 1.0, -1.0, 1.0)
    action[1] = np.clip(float(row["action_P_green_buy"]) / max(1e-6, params.P_green_buy_max), 0.0, 1.0)
    action[2] = np.clip(float(row["action_P_fc"]) / max(1e-6, params.P_fc_max), 0.0, 1.0)
    action[3] = np.clip(float(row["action_P_hp"]) / max(1e-6, params.P_hp_max), 0.0, 1.0)
    action[4] = np.clip(float(row["action_P_el"]) / max(1e-6, params.P_el_max), 0.0, 1.0)
    action[5] = np.clip(
        (float(row["action_E_cold_ch"]) - float(row["action_E_cold_dis"])) / max(1e-6, params.cold_io_max),
        -1.0,
        1.0,
    )
    action[6] = np.clip(
        (float(row["action_E_hot_ch"]) - float(row["action_E_hot_dis"])) / max(1e-6, params.hot_io_max),
        -1.0,
        1.0,
    )
    action[7] = np.clip(
        (float(row["action_h_ch_loc"]) - float(row["action_h_dis_loc"])) / max(1e-6, params.h_loc_io_max),
        -1.0,
        1.0,
    )
    action[8] = 1.0 if float(row["action_h_load"]) > 1e-6 else -1.0
    return action


def build_cost_proxy(info: dict) -> float:
    return float(
        info.get("elec_cost", 0.0)
        + info.get("queue_penalty", 0.0)
        + info.get("curtail_cost", 0.0)
        + info.get("trip_cost", 0.0)
        + info.get("heat_shortfall_penalty", 0.0)
        + info.get("constraint_penalty", 0.0)
        + info.get("smooth_penalty", 0.0)
        + info.get("green_penalty", 0.0)
        - info.get("heat_revenue", 0.0)
    )


def build_action_grid() -> np.ndarray:
    levels = [-1.0, 0.0, 1.0]
    actions: list[list[float]] = []
    for load in [0.0, 0.5, 1.0]:
        for green in [0.0, 0.5, 1.0]:
            for fc in [0.0, 0.5, 1.0]:
                for hp in [0.0, 0.5, 1.0]:
                    for el in [0.0, 0.5, 1.0]:
                        for cold in levels:
                            for hot in levels:
                                for loc in levels:
                                    for trip in [0.0, 1.0]:
                                        actions.append([load, green, fc, hp, el, cold, hot, loc, trip])
    return np.asarray(actions, dtype=np.float32)


def plan_with_rollout_search(
    env: DCH2RLEnv,
    depth: int,
    beam_width: int,
    action_grid: np.ndarray,
) -> np.ndarray:
    if env.state is None:
        raise RuntimeError("Environment must be reset before planning.")

    candidates: list[tuple[float, list[np.ndarray], DCH2RLEnv]] = [(0.0, [], env.clone())]
    effective_depth = max(1, depth)
    for _ in range(effective_depth):
        expanded: list[tuple[float, list[np.ndarray], DCH2RLEnv]] = []
        for cumulative_reward, action_prefix, branch_env in candidates:
            if branch_env.done:
                expanded.append((cumulative_reward, action_prefix, branch_env))
                continue
            for action in action_grid:
                trial_env = branch_env.clone()
                _, reward, terminated, truncated, _ = trial_env.step(action)
                expanded.append((cumulative_reward + float(reward), action_prefix + [action.copy()], trial_env))
        expanded.sort(key=lambda item: item[0], reverse=True)
        candidates = expanded[:beam_width]
        if all(candidate_env.done for _, _, candidate_env in candidates):
            break

    if not candidates or not candidates[0][1]:
        return np.zeros(env.action_dim, dtype=np.float32)
    return np.asarray(candidates[0][1][0], dtype=np.float32)


def evaluate_rollout_planner(
    policy_name: str,
    env: ScenarioSamplerEnv,
    episode_ids: list[int],
    depth: int = 2,
    beam_width: int = 32,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    action_grid = build_action_grid()

    def planner_policy(_obs: np.ndarray, episode_id: int, _step: int) -> np.ndarray:
        _ = episode_id
        return plan_with_rollout_search(env.env, depth=depth, beam_width=beam_width, action_grid=action_grid)

    return evaluate_policy(policy_name, env, episode_ids, planner_policy)


def simple_rule_policy(obs: np.ndarray, env_like) -> np.ndarray:
    base_env = env_like.env if hasattr(env_like, "env") else env_like
    state = base_env.state
    if state is None:
        action_dim = env_like.action_dim if hasattr(env_like, "action_dim") else base_env.action_dim
        return np.zeros(action_dim, dtype=np.float32)

    params = base_env.params
    t = state.t
    queue = float(state.queue)
    h_dem = float(params.H_dem[t])
    p_re = max(0.0, float(params.P_re[t]))
    price_buy = float(params.price_buy[t])
    price_green = float(params.price_green[t])

    action = np.zeros(9, dtype=np.float32)

    if queue > 0.0:
        if p_re > 0.25 * max(1e-6, params.P_grid_max) or price_buy <= np.quantile(np.asarray(params.price_buy, dtype=np.float64), 0.35):
            action[0] = np.float32(np.clip(min(1.0, queue / max(1e-6, params.L_exec_max)), 0.25, 1.0))
        else:
            action[0] = 0.0

    green_gap = params.green_power_share_min * max(1e-6, state.cumulative_elec_demand) - state.cumulative_green
    if green_gap > 0.0 or price_green <= price_buy:
        action[1] = np.float32(0.5 if green_gap <= 0.0 else 1.0)

    if h_dem > 0.0:
        if state.e_hot > 0.15 * params.E_hot_max:
            action[6] = -0.5
        action[3] = 0.8
    elif state.e_hot < 0.2 * params.E_hot_max and p_re > 0.1 * max(1e-6, params.P_grid_max):
        action[6] = 0.4
        action[3] = 0.35

    if state.e_cold < 0.2 * params.E_cold_max and p_re > 0.1 * max(1e-6, params.P_grid_max):
        action[5] = 0.4
    elif state.e_cold > 0.7 * params.E_cold_max:
        action[5] = -0.3

    if p_re > 0.4 * max(1e-6, params.P_grid_max) and state.s_loc < 0.75 * params.S_loc_max:
        action[4] = 0.35

    if price_buy >= np.quantile(np.asarray(params.price_buy, dtype=np.float64), 0.7) and state.s_loc > 0.15 * params.S_loc_max:
        action[2] = 0.35
        action[7] = -0.25

    if state.s_src > 0.25 * params.S_src_max and state.s_loc < 0.35 * params.S_loc_max and state.transit_h2_hist.sum() < 1e-6:
        action[8] = 1.0

    return np.clip(action, -1.0, 1.0).astype(np.float32)


def rollout_policy_on_env(policy_name: str, env: DCH2RLEnv, policy_fn) -> tuple[pd.DataFrame, dict[str, float]]:
    obs, _ = env.reset(seed=42)
    done = False
    step = 0
    total_reward = 0.0
    total_cost = 0.0
    rows: list[dict[str, float | int | str]] = []
    while not done:
        action = np.asarray(policy_fn(obs, step), dtype=np.float32)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        total_reward += float(reward)
        total_cost += build_cost_proxy(info)
        row = {
            "policy": policy_name,
            "t": int(step),
            "reward": float(reward),
            "cost_proxy": float(build_cost_proxy(info)),
            "P_buy": float(info.get("P_buy", 0.0)),
            "P_green_buy": float(info.get("P_green_buy", 0.0)),
            "P_fc": float(info.get("P_fc", 0.0)),
            "P_hp": float(info.get("P_hp", 0.0)),
            "P_el": float(info.get("P_el", 0.0)),
            "Q": float(info.get("Q", 0.0)),
            "green_share": float(info.get("green_share", 0.0)),
            "H_sup": float(info.get("H_sup", 0.0)),
            "H_dem": float(env.params.H_dem[step]),
            "S_src": float(info.get("S_src", 0.0)),
            "S_loc": float(info.get("S_loc", 0.0)),
            "E_hot": float(info.get("E_hot", 0.0)),
            "E_cold": float(info.get("E_cold", 0.0)),
            "objective_cost": float(info.get("objective_cost", 0.0)),
        }
        for idx, action_name in enumerate(ACTION_NAMES):
            row[action_name] = float(action[idx])
        rows.append(row)
        obs = next_obs
        step += 1
    return pd.DataFrame(rows), {"return": total_reward, "cost_proxy": total_cost, "steps": step}


def plot_annual_operation_curves(output_dir: Path, annual_df: pd.DataFrame) -> None:
    if annual_df.empty:
        return
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True)
    for policy_name, frame in annual_df.groupby("policy"):
        axes[0].plot(frame["t"], frame["P_buy"], label=f"{policy_name}:P_buy")
        axes[0].plot(frame["t"], frame["P_fc"], label=f"{policy_name}:P_fc", alpha=0.8)
        axes[1].plot(frame["t"], frame["P_hp"], label=f"{policy_name}:P_hp")
        axes[1].plot(frame["t"], frame["P_el"], label=f"{policy_name}:P_el", alpha=0.8)
        axes[2].plot(frame["t"], frame["Q"], label=f"{policy_name}:Q")
        axes[2].plot(frame["t"], frame["green_share"], label=f"{policy_name}:green_share", alpha=0.8)
        axes[3].plot(frame["t"], frame["H_sup"], label=f"{policy_name}:H_sup")
    first_policy = next(iter(annual_df.groupby("policy")))[1]
    axes[3].plot(first_policy["t"], first_policy["H_dem"], label="H_dem", linestyle="--", color="#111111")
    axes[0].set_title("Annual Operation Curves")
    axes[0].set_ylabel("Electric power")
    axes[1].set_ylabel("HP / Electrolyzer")
    axes[2].set_ylabel("Queue / Green share")
    axes[3].set_ylabel("Heat")
    axes[3].set_xlabel("Hour")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(output_dir / "annual_operation_curves.png", dpi=160)
    plt.close(fig)


def replay_expert_transitions(
    library: ScenarioLibrary,
    expert_df: pd.DataFrame,
    episode_ids: Iterable[int],
) -> tuple[list[Transition], pd.DataFrame]:
    env = DCH2RLEnv(params=library.get_params(next(iter(episode_ids))))
    transitions: list[Transition] = []
    rows = []
    for episode_id in episode_ids:
        params = library.get_params(int(episode_id))
        env.set_params(params)
        obs, _ = env.reset(seed=int(episode_id))
        episode_return = 0.0
        episode_cost = 0.0
        ep_rows = expert_df[expert_df["episode_id"] == int(episode_id)].sort_values("t")
        for _, row in ep_rows.iterrows():
            action = expert_row_to_action(row, params)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            transitions.append(
                Transition(
                    obs=np.asarray(obs, dtype=np.float32),
                    action=np.asarray(action, dtype=np.float32),
                    reward=float(reward),
                    next_obs=np.asarray(next_obs, dtype=np.float32),
                    done=done,
                    episode_id=int(episode_id),
                    step=int(row["t"]),
                )
            )
            episode_return += float(reward)
            episode_cost += build_cost_proxy(info)
            obs = next_obs
        rows.append(
            {
                "episode_id": int(episode_id),
                "return": episode_return,
                "cost_proxy": episode_cost,
                "steps": int(len(ep_rows)),
                "policy": "expert",
            }
        )
    return transitions, pd.DataFrame(rows)


def evaluate_policy(
    policy_name: str,
    env: ScenarioSamplerEnv,
    episode_ids: list[int],
    policy_fn,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    episode_rows = []
    trace_rows = []
    for episode_id in episode_ids:
        obs, _ = env.reset(seed=episode_id, episode_id=episode_id)
        done = False
        total_reward = 0.0
        total_cost = 0.0
        step = 0
        while not done:
            action = np.asarray(policy_fn(obs, episode_id, step), dtype=np.float32)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            total_reward += float(reward)
            total_cost += build_cost_proxy(info)
            trace_row = {
                "policy": policy_name,
                "episode_id": int(episode_id),
                "t": int(step),
                "reward": float(reward),
                "P_buy": float(info["P_buy"]),
                "P_sell": float(info.get("P_sell", 0.0)),
                "P_cur": float(info.get("P_cur", 0.0)),
                "P_green_use": float(info.get("P_green_use", 0.0)),
                "P_green_buy": float(info.get("P_green_buy", 0.0)),
                "P_fc": float(info["P_fc"]),
                "P_fc_green": float(info.get("P_fc_green", 0.0)),
                "P_hp": float(info["P_hp"]),
                "P_el": float(info.get("P_el", 0.0)),
                "co2_grid_import": float(info.get("co2_grid_import", 0.0)),
                "grid_carbon_factor": float(info.get("grid_carbon_factor", 0.0)),
                "green_share": float(info.get("green_share", 0.0)),
                "green_deficit": float(info.get("green_deficit", 0.0)),
                "Q": float(info["Q"]),
                "H_sup": float(info["H_sup"]),
                "S_src": float(info["S_src"]),
                "S_loc": float(info["S_loc"]),
                "E_hot": float(info["E_hot"]),
                "E_cold": float(info["E_cold"]),
                "elec_cost": float(info.get("elec_cost", 0.0)),
                "queue_penalty": float(info.get("queue_penalty", 0.0)),
                "curtail_cost": float(info.get("curtail_cost", 0.0)),
                "trip_cost": float(info.get("trip_cost", 0.0)),
                "heat_shortfall_penalty": float(info.get("heat_shortfall_penalty", 0.0)),
                "constraint_penalty": float(info.get("constraint_penalty", 0.0)),
                "smooth_penalty": float(info.get("smooth_penalty", 0.0)),
                "green_penalty": float(info.get("green_penalty", 0.0)),
                "objective_cost": float(info.get("objective_cost", 0.0)),
                "source_violation": float(info["source_violation"]),
                "h2_balance_gap": float(info["h2_balance_gap"]),
            }
            for idx, action_name in enumerate(ACTION_NAMES):
                trace_row[action_name] = float(action[idx])
            trace_rows.append(trace_row)
            obs = next_obs
            step += 1
        episode_rows.append(
            {
                "policy": policy_name,
                "episode_id": int(episode_id),
                "return": total_reward,
                "cost_proxy": total_cost,
                "steps": int(step),
            }
        )
    return pd.DataFrame(episode_rows), pd.DataFrame(trace_rows)


def moving_average(values: list[float], window: int) -> np.ndarray:
    if not values:
        return np.asarray([], dtype=float)
    arr = np.asarray(values, dtype=float)
    window = max(1, min(window, len(arr)))
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(arr, kernel, mode="same")


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_training(output_dir: Path, episode_df: pd.DataFrame, update_df: pd.DataFrame, eval_df: pd.DataFrame) -> None:
    if not episode_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.plot(episode_df["episode_index"], episode_df["episode_return"], label="return", color="#0a7ea4", alpha=0.45)
        ax.plot(
            episode_df["episode_index"],
            moving_average(episode_df["episode_return"].tolist(), window=10),
            label="moving_avg_10",
            color="#c84c09",
            linewidth=2.0,
        )
        ax.set_title("SAC Training Episode Returns")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / "training_returns.png", dpi=160)
        plt.close(fig)

    if not update_df.empty:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True)
        axes[0].plot(update_df["gradient_step"], update_df["critic1_loss"], label="critic1_loss", color="#0a7ea4")
        axes[0].plot(update_df["gradient_step"], update_df["critic2_loss"], label="critic2_loss", color="#0b6e4f")
        axes[0].plot(update_df["gradient_step"], update_df["actor_loss"], label="actor_loss", color="#c84c09")
        axes[0].grid(alpha=0.25)
        axes[0].legend(frameon=False, ncol=3)
        axes[0].set_title("SAC Loss Curves")
        axes[1].plot(update_df["gradient_step"], update_df["alpha"], label="alpha", color="#5c2e91")
        axes[1].plot(update_df["gradient_step"], update_df["q_mean"], label="q_mean", color="#444444")
        axes[1].grid(alpha=0.25)
        axes[1].legend(frameon=False, ncol=2)
        axes[1].set_xlabel("Gradient step")
        fig.tight_layout()
        fig.savefig(output_dir / "sac_losses.png", dpi=160)
        plt.close(fig)

    if not eval_df.empty:
        fig, ax = plt.subplots(figsize=(9.6, 4.8))
        for policy_name, frame in eval_df.groupby("policy"):
            if policy_name.startswith("sac"):
                ax.plot(frame["timesteps"], frame["mean_return"], marker="o", label=policy_name)
        for policy_name, frame in eval_df.groupby("policy"):
            if policy_name in {"expert", "zero", "rule"}:
                ax.axhline(frame["mean_return"].iloc[0], linestyle="--", linewidth=1.4, label=f"{policy_name}_baseline")
        ax.set_title("Validation Return During Training")
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Mean return")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / "eval_returns.png", dpi=160)
        plt.close(fig)


def plot_rollout_comparison(output_dir: Path, trace_df: pd.DataFrame, episode_id: int) -> None:
    frame = trace_df[trace_df["episode_id"] == episode_id].copy()
    if frame.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for policy_name, policy_frame in frame.groupby("policy"):
        axes[0].plot(policy_frame["t"], policy_frame["P_buy"], label=f"{policy_name}:P_buy")
        axes[1].plot(policy_frame["t"], policy_frame["Q"], label=f"{policy_name}:Q")
        axes[1].plot(policy_frame["t"], policy_frame["H_sup"], label=f"{policy_name}:H_sup", linestyle="--")
        axes[2].plot(policy_frame["t"], policy_frame["reward"], label=f"{policy_name}:reward")
    axes[0].set_title(f"Policy Rollout Comparison | Episode {episode_id}")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, ncol=2)
    axes[2].set_xlabel("Hour")
    fig.tight_layout()
    fig.savefig(output_dir / "policy_rollout_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a SAC agent for the DC-H2 environment.")
    parser.add_argument("--dataset", default=str(BASE_DIR / "package" / "dataset_B302_1 2026.01.15.csv"))
    parser.add_argument("--output_dir", default=str(BASE_DIR / "sac_outputs"))
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--solver", default=None)
    parser.add_argument("--total_timesteps", type=int, default=30000)
    parser.add_argument("--buffer_size", type=int, default=100000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_starts", type=int, default=1024)
    parser.add_argument("--random_steps", type=int, default=512)
    parser.add_argument("--updates_per_step", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--reward_scale", type=float, default=1e-3)
    parser.add_argument("--bc_epochs", type=int, default=20)
    parser.add_argument("--bc_batch_size", type=int, default=128)
    parser.add_argument("--online_bc_coef", type=float, default=0.05)
    parser.add_argument("--online_bc_batch_size", type=int, default=128)
    parser.add_argument("--planner_depth", type=int, default=2)
    parser.add_argument("--planner_beam_width", type=int, default=32)
    parser.add_argument("--enable_planner_baseline", type=int, default=0)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--eval_only", type=int, default=0)
    parser.add_argument("--annual_rollout", type=int, default=0)
    parser.add_argument("--annual_horizon_hours", type=int, default=24 * 365)
    parser.add_argument("--eval_interval", type=int, default=2500)
    args = parser.parse_args()

    set_global_seed(args.seed)
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "datasets"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset_csv = Path(args.dataset)
    scenario_csv = data_dir / "rl_scenarios.csv"
    expert_csv = data_dir / "expert_trajectories.csv"

    print("Generating scenario dataset...", flush=True)
    generate_scenarios(scenario_csv, dataset_csv, args.episodes, args.seed)
    print("Generating expert trajectories...", flush=True)
    export_experts(expert_csv, dataset_csv, scenario_csv, args.solver)

    library = ScenarioLibrary(scenario_csv, dataset_csv)
    expert_df = pd.read_csv(expert_csv)
    split_ids = split_episode_ids(library.episode_ids, args.seed, args.train_ratio, args.val_ratio)
    save_json(output_dir / "episode_splits.json", split_ids)

    train_env = ScenarioSamplerEnv(library, split_ids["train"], sample_mode="random", seed=args.seed)
    val_env = ScenarioSamplerEnv(library, split_ids["val"], sample_mode="sequential", seed=args.seed + 1)
    test_env = ScenarioSamplerEnv(library, split_ids["test"], sample_mode="sequential", seed=args.seed + 2)

    expert_train_transitions, expert_train_summary = replay_expert_transitions(library, expert_df, split_ids["train"])
    _, expert_val_summary = replay_expert_transitions(library, expert_df, split_ids["val"])
    _, expert_test_summary = replay_expert_transitions(library, expert_df, split_ids["test"])

    obs_dim = train_env.obs_dim
    action_dim = train_env.action_dim
    checkpoint = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)

    normalizer = RunningNormalizer(obs_dim)
    if expert_train_transitions:
        obs_stack = np.vstack([transition.obs for transition in expert_train_transitions] + [transition.next_obs for transition in expert_train_transitions])
        normalizer.update_batch(obs_stack)
    if checkpoint is not None:
        checkpoint_normalizer = checkpoint.get("normalizer", {})
        if checkpoint_normalizer:
            normalizer.count = float(checkpoint_normalizer.get("count", normalizer.count))
            normalizer.mean = np.asarray(checkpoint_normalizer.get("mean", normalizer.mean.tolist()), dtype=np.float64)
            saved_std = np.asarray(checkpoint_normalizer.get("std", normalizer.std.tolist()), dtype=np.float64)
            if normalizer.count > 1:
                normalizer.m2 = np.square(saved_std) * max(1.0, normalizer.count - 1.0)
            else:
                normalizer.m2 = np.ones(obs_dim, dtype=np.float64)

    agent = SACAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=device,
        gamma=args.gamma,
        tau=args.tau,
        lr=args.lr,
    )
    if checkpoint is not None:
        agent.load_state(checkpoint["agent_state"])

    expert_obs = np.vstack([transition.obs for transition in expert_train_transitions]) if expert_train_transitions else np.zeros((0, obs_dim), dtype=np.float32)
    expert_actions = np.vstack([transition.action for transition in expert_train_transitions]) if expert_train_transitions else np.zeros((0, action_dim), dtype=np.float32)
    bc_history = [] if args.eval_only else agent.pretrain_behavior(expert_obs, expert_actions, normalizer, args.bc_epochs, args.bc_batch_size)

    def sample_expert_batch(batch_size: int) -> tuple[np.ndarray, np.ndarray] | None:
        if len(expert_obs) == 0:
            return None
        size = min(batch_size, len(expert_obs))
        idx = np.random.randint(0, len(expert_obs), size=size)
        return expert_obs[idx], expert_actions[idx]

    replay_buffer = ReplayBuffer(obs_dim, action_dim, args.buffer_size)
    for transition in expert_train_transitions:
        replay_buffer.add(
            transition.obs,
            transition.action,
            transition.reward * args.reward_scale,
            transition.next_obs,
            transition.done,
        )

    training_rows = []
    update_rows = []
    eval_rows = []
    constraint_tracker = {
        "objective_cost": 0.0,
        "constraint_penalty": 0.0,
        "heat_shortfall_penalty": 0.0,
        "green_penalty": 0.0,
        "steps": 0,
    }

    val_expert_mean = float(expert_val_summary["return"].mean()) if not expert_val_summary.empty else 0.0
    eval_rows.append({"timesteps": 0, "policy": "expert", "mean_return": val_expert_mean, "mean_cost_proxy": float(expert_val_summary["cost_proxy"].mean()) if not expert_val_summary.empty else 0.0})

    planner_enabled = bool(args.enable_planner_baseline)
    planner_val_summary = pd.DataFrame()
    if planner_enabled:
        planner_val_summary, _ = evaluate_rollout_planner(
            "planner",
            val_env,
            split_ids["val"],
            depth=args.planner_depth,
            beam_width=args.planner_beam_width,
        )
        eval_rows.append(
            {
                "timesteps": 0,
                "policy": "planner",
                "mean_return": float(planner_val_summary["return"].mean()) if not planner_val_summary.empty else 0.0,
                "mean_cost_proxy": float(planner_val_summary["cost_proxy"].mean()) if not planner_val_summary.empty else 0.0,
            }
        )

    def rule_policy(obs_input: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return simple_rule_policy(obs_input, val_env)

    rule_val_summary, _ = evaluate_policy("rule", val_env, split_ids["val"], rule_policy)
    eval_rows.append({"timesteps": 0, "policy": "rule", "mean_return": float(rule_val_summary["return"].mean()), "mean_cost_proxy": float(rule_val_summary["cost_proxy"].mean())})

    def zero_policy(_obs: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return np.zeros(action_dim, dtype=np.float32)

    zero_val_summary, _ = evaluate_policy("zero", val_env, split_ids["val"], zero_policy)
    eval_rows.append({"timesteps": 0, "policy": "zero", "mean_return": float(zero_val_summary["return"].mean()), "mean_cost_proxy": float(zero_val_summary["cost_proxy"].mean())})

    def sac_policy(current_obs: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return agent.act(current_obs, normalizer, deterministic=True)

    if args.eval_only:
        sac_val_summary, _ = evaluate_policy("sac_val", val_env, split_ids["val"], sac_policy)
        eval_rows.append(
            {
                "timesteps": 0,
                "policy": "sac_val",
                "mean_return": float(sac_val_summary["return"].mean()),
                "mean_cost_proxy": float(sac_val_summary["cost_proxy"].mean()),
            }
        )

        sac_test_summary, sac_test_trace = evaluate_policy("sac_test", test_env, split_ids["test"], sac_policy)

        def rule_test_policy(obs_input: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
            return simple_rule_policy(obs_input, test_env)

        rule_test_summary, rule_test_trace = evaluate_policy("rule", test_env, split_ids["test"], rule_test_policy)
        zero_test_summary, zero_test_trace = evaluate_policy("zero", test_env, split_ids["test"], zero_policy)
        expert_test_trace = pd.DataFrame()
        if not expert_test_summary.empty:
            _, expert_test_trace = evaluate_policy(
                "expert",
                test_env,
                split_ids["test"],
                lambda _obs, episode_id, step: expert_row_to_action(
                    expert_df[(expert_df["episode_id"] == int(episode_id)) & (expert_df["t"] == int(step))].iloc[0],
                    library.get_params(int(episode_id)),
                ),
            )

        summary_frames = [
            expert_train_summary.assign(split="train"),
            expert_val_summary.assign(split="val"),
            expert_test_summary.assign(split="test"),
            rule_test_summary.assign(split="test"),
            sac_test_summary.assign(split="test"),
            zero_test_summary.assign(split="test"),
        ]
        summary_df = pd.concat(summary_frames, ignore_index=True)
        summary_df.to_csv(output_dir / "policy_episode_summary.csv", index=False)

        trace_df = pd.concat([sac_test_trace, rule_test_trace, zero_test_trace, expert_test_trace], ignore_index=True)
        trace_df.to_csv(output_dir / "policy_rollout_traces.csv", index=False)

        eval_df = pd.DataFrame(eval_rows)
        eval_df.to_csv(output_dir / "eval_history.csv", index=False)
        plot_training(output_dir, pd.DataFrame(), pd.DataFrame(), eval_df)
        if split_ids["test"]:
            plot_rollout_comparison(output_dir, trace_df, split_ids["test"][0])

        final_metrics = {
            "seed": args.seed,
            "episodes": args.episodes,
            "train_episode_count": len(split_ids["train"]),
            "val_episode_count": len(split_ids["val"]),
            "test_episode_count": len(split_ids["test"]),
            "eval_only": True,
            "checkpoint": args.checkpoint,
            "test_mean_return": float(sac_test_summary["return"].mean()),
            "test_mean_cost_proxy": float(sac_test_summary["cost_proxy"].mean()),
            "test_rule_mean_return": float(rule_test_summary["return"].mean()),
            "test_zero_mean_return": float(zero_test_summary["return"].mean()),
            "test_expert_mean_return": float(expert_test_summary["return"].mean()) if not expert_test_summary.empty else 0.0,
        }
        save_json(output_dir / "metrics.json", final_metrics)
        print(f"saved_to={output_dir}", flush=True)
        return

    if args.annual_rollout:
        annual_params = load_params_from_csv(str(dataset_csv), horizon_hours=int(args.annual_horizon_hours))
        annual_env_sac = DCH2RLEnv(params=annual_params)
        annual_sac_df, annual_sac_metrics = rollout_policy_on_env(
            "sac",
            annual_env_sac,
            lambda obs, step: agent.act(obs, normalizer, deterministic=True),
        )

        annual_env_rule = DCH2RLEnv(params=annual_params)
        annual_rule_df, annual_rule_metrics = rollout_policy_on_env(
            "rule",
            annual_env_rule,
            lambda obs, step: simple_rule_policy(obs, annual_env_rule),
        )

        annual_df = pd.concat([annual_sac_df, annual_rule_df], ignore_index=True)
        annual_df.to_csv(output_dir / "annual_rollout_curves.csv", index=False)
        plot_annual_operation_curves(output_dir, annual_df)

        annual_metrics = {
            "seed": args.seed,
            "annual_rollout": True,
            "annual_horizon_hours": int(annual_params.T),
            "checkpoint": args.checkpoint,
            "sac_return": float(annual_sac_metrics["return"]),
            "sac_cost_proxy": float(annual_sac_metrics["cost_proxy"]),
            "rule_return": float(annual_rule_metrics["return"]),
            "rule_cost_proxy": float(annual_rule_metrics["cost_proxy"]),
        }
        save_json(output_dir / "annual_metrics.json", annual_metrics)
        print(f"saved_to={output_dir}", flush=True)
        return

    obs, info = train_env.reset(seed=args.seed)
    normalizer.update_batch(obs[None, :])
    episode_return = 0.0
    episode_index = 0
    gradient_step = 0
    best_val_return = -float("inf")
    best_agent_state: dict | None = None
    best_norm_stats: dict[str, object] | None = None

    for step in range(1, args.total_timesteps + 1):
        if step <= args.random_steps:
            action = np.random.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
        else:
            action = agent.act(obs, normalizer, deterministic=False)

        next_obs, reward, terminated, truncated, info = train_env.step(action)
        done = bool(terminated or truncated)
        normalizer.update_batch(np.vstack([obs, next_obs]))
        replay_buffer.add(obs, action, reward * args.reward_scale, next_obs, done)
        episode_return += float(reward)
        constraint_tracker["objective_cost"] += float(info.get("objective_cost", 0.0))
        constraint_tracker["constraint_penalty"] += float(info.get("constraint_penalty", 0.0))
        constraint_tracker["heat_shortfall_penalty"] += float(info.get("heat_shortfall_penalty", 0.0))
        constraint_tracker["green_penalty"] += float(info.get("green_penalty", 0.0))
        constraint_tracker["steps"] += 1
        obs = next_obs

        if replay_buffer.size >= max(args.learning_starts, args.batch_size):
            for _ in range(args.updates_per_step):
                metrics = agent.update(
                    replay_buffer.sample(args.batch_size, device=device),
                    normalizer,
                    expert_batch=sample_expert_batch(args.online_bc_batch_size),
                    bc_coef=args.online_bc_coef,
                )
                gradient_step += 1
                metrics["gradient_step"] = gradient_step
                update_rows.append(metrics)

        if done:
            episode_index += 1
            training_rows.append(
                {
                    "episode_index": episode_index,
                    "timesteps": step,
                    "episode_id": int(info["episode_id"]),
                    "episode_return": episode_return,
                    "steps": int(info["episode_step"] + 1),
                    "mean_objective_cost": constraint_tracker["objective_cost"] / max(1, constraint_tracker["steps"]),
                    "mean_constraint_penalty": constraint_tracker["constraint_penalty"] / max(1, constraint_tracker["steps"]),
                    "mean_heat_shortfall_penalty": constraint_tracker["heat_shortfall_penalty"] / max(1, constraint_tracker["steps"]),
                    "mean_green_penalty": constraint_tracker["green_penalty"] / max(1, constraint_tracker["steps"]),
                }
            )
            obs, info = train_env.reset()
            normalizer.update_batch(obs[None, :])
            episode_return = 0.0
            constraint_tracker = {
                "objective_cost": 0.0,
                "constraint_penalty": 0.0,
                "heat_shortfall_penalty": 0.0,
                "green_penalty": 0.0,
                "steps": 0,
            }

        if step % args.eval_interval == 0 or step == args.total_timesteps:
            def sac_policy(current_obs: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
                return agent.act(current_obs, normalizer, deterministic=True)

            val_summary, _ = evaluate_policy("sac_val", val_env, split_ids["val"], sac_policy)
            mean_return = float(val_summary["return"].mean())
            mean_cost_proxy = float(val_summary["cost_proxy"].mean())
            eval_rows.append(
                {
                    "timesteps": step,
                    "policy": "sac_val",
                    "mean_return": mean_return,
                    "mean_cost_proxy": mean_cost_proxy,
                }
            )
            print(f"eval step={step} mean_return={mean_return:.3f} mean_cost={mean_cost_proxy:.3f}", flush=True)
            if mean_return > best_val_return:
                best_val_return = mean_return
                best_agent_state = agent.get_state()
                best_norm_stats = {
                    "count": normalizer.count,
                    "mean": normalizer.mean.copy(),
                    "m2": normalizer.m2.copy(),
                }
                agent.save(
                    output_dir / "best_sac_model.pt",
                    normalizer,
                    {"timesteps": step, "best_val_return": best_val_return},
                )

    episode_df = pd.DataFrame(training_rows)
    update_df = pd.DataFrame(update_rows)
    eval_df = pd.DataFrame(eval_rows)
    episode_df.to_csv(output_dir / "training_episode_returns.csv", index=False)
    update_df.to_csv(output_dir / "update_history.csv", index=False)
    eval_df.to_csv(output_dir / "eval_history.csv", index=False)
    pd.DataFrame(bc_history).to_csv(output_dir / "behavior_cloning_history.csv", index=False)

    if best_agent_state is not None:
        agent.load_state(best_agent_state)
    if best_norm_stats is not None:
        normalizer.count = float(best_norm_stats["count"])
        normalizer.mean = np.asarray(best_norm_stats["mean"], dtype=np.float64)
        normalizer.m2 = np.asarray(best_norm_stats["m2"], dtype=np.float64)

    def sac_test_policy(current_obs: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return agent.act(current_obs, normalizer, deterministic=True)

    sac_test_summary, sac_test_trace = evaluate_policy("sac_test", test_env, split_ids["test"], sac_test_policy)

    def rule_test_policy(obs_input: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return simple_rule_policy(obs_input, test_env)

    rule_test_summary, rule_test_trace = evaluate_policy("rule", test_env, split_ids["test"], rule_test_policy)
    zero_test_summary, zero_test_trace = evaluate_policy("zero", test_env, split_ids["test"], zero_policy)
    planner_test_summary = pd.DataFrame()
    planner_test_trace = pd.DataFrame()
    if planner_enabled:
        planner_test_summary, planner_test_trace = evaluate_rollout_planner(
            "planner",
            test_env,
            split_ids["test"],
            depth=args.planner_depth,
            beam_width=args.planner_beam_width,
        )
    expert_test_trace = pd.DataFrame()
    if not expert_test_summary.empty:
        _, expert_test_trace = evaluate_policy(
            "expert",
            test_env,
            split_ids["test"],
            lambda _obs, episode_id, step: expert_row_to_action(
                expert_df[(expert_df["episode_id"] == int(episode_id)) & (expert_df["t"] == int(step))].iloc[0],
                library.get_params(int(episode_id)),
            ),
        )

    summary_frames = [
        expert_train_summary.assign(split="train"),
        expert_val_summary.assign(split="val"),
        expert_test_summary.assign(split="test"),
        rule_test_summary.assign(split="test"),
        sac_test_summary.assign(split="test"),
        zero_test_summary.assign(split="test"),
    ]
    if not planner_test_summary.empty:
        summary_frames.insert(3, planner_test_summary.assign(split="test"))
    summary_df = pd.concat(summary_frames, ignore_index=True)
    summary_df.to_csv(output_dir / "policy_episode_summary.csv", index=False)

    trace_frames = [sac_test_trace, rule_test_trace, zero_test_trace, expert_test_trace]
    if not planner_test_trace.empty:
        trace_frames.insert(3, planner_test_trace)
    trace_df = pd.concat(trace_frames, ignore_index=True)
    trace_df.to_csv(output_dir / "policy_rollout_traces.csv", index=False)

    plot_training(output_dir, episode_df, update_df, eval_df)
    if split_ids["test"]:
        plot_rollout_comparison(output_dir, trace_df, split_ids["test"][0])

    final_metrics = {
        "seed": args.seed,
        "episodes": args.episodes,
        "train_episode_count": len(split_ids["train"]),
        "val_episode_count": len(split_ids["val"]),
        "test_episode_count": len(split_ids["test"]),
        "total_timesteps": args.total_timesteps,
        "buffer_size": replay_buffer.size,
        "expert_prefill_transitions": len(expert_train_transitions),
        "planner_enabled": planner_enabled,
        "planner_depth": args.planner_depth,
        "planner_beam_width": args.planner_beam_width,
        "best_val_return": best_val_return,
        "test_mean_return": float(sac_test_summary["return"].mean()),
        "test_mean_cost_proxy": float(sac_test_summary["cost_proxy"].mean()),
        "test_rule_mean_return": float(rule_test_summary["return"].mean()),
        "test_zero_mean_return": float(zero_test_summary["return"].mean()),
        "test_expert_mean_return": float(expert_test_summary["return"].mean()) if not expert_test_summary.empty else 0.0,
        "test_planner_mean_return": float(planner_test_summary["return"].mean()) if not planner_test_summary.empty else 0.0,
    }
    save_json(output_dir / "metrics.json", final_metrics)
    agent.save(output_dir / "final_sac_model.pt", normalizer, final_metrics)

    print(f"saved_to={output_dir}", flush=True)


if __name__ == "__main__":
    main()
