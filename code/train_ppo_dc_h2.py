from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from train_sac_dc_h2 import (
        ACTION_NAMES,
        RunningNormalizer,
        ScenarioLibrary,
        ScenarioSamplerEnv,
        evaluate_policy,
        generate_scenarios,
        moving_average,
        plot_rollout_comparison,
        save_json,
        set_global_seed,
        simple_rule_policy,
        split_episode_ids,
    )
    from model_dc_h2 import BASE_DIR
except ModuleNotFoundError:
    from .train_sac_dc_h2 import (
        ACTION_NAMES,
        RunningNormalizer,
        ScenarioLibrary,
        ScenarioSamplerEnv,
        evaluate_policy,
        generate_scenarios,
        moving_average,
        plot_rollout_comparison,
        save_json,
        set_global_seed,
        simple_rule_policy,
        split_episode_ids,
    )
    from .model_dc_h2 import BASE_DIR


def build_mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    last_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.extend([nn.Linear(last_dim, hidden_dim), nn.ReLU()])
        last_dim = hidden_dim
    layers.append(nn.Linear(last_dim, output_dim))
    return nn.Sequential(*layers)


class PPOActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: tuple[int, int] = (256, 256)):
        super().__init__()
        self.actor_mean = build_mlp(obs_dim, hidden_dims, action_dim)
        self.critic = build_mlp(obs_dim, hidden_dims, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.2))
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor_mean[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor_mean[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

    def _dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor_mean(obs)
        log_std = self.log_std.clamp(-5.0, 1.0).expand_as(mean)
        std = log_std.exp()
        return torch.distributions.Normal(mean, std)

    @staticmethod
    def _tanh_log_prob(dist: torch.distributions.Normal, raw_action: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        log_prob = dist.log_prob(raw_action) - torch.log(1.0 - action.pow(2) + 1e-6)
        return log_prob.sum(dim=-1)

    @staticmethod
    def _inverse_tanh(action: torch.Tensor) -> torch.Tensor:
        clipped = action.clamp(-0.999999, 0.999999)
        return 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))

    def sample_action(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        raw_action = dist.rsample()
        action = torch.tanh(raw_action)
        log_prob = self._tanh_log_prob(dist, raw_action, action)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, value

    def evaluate_actions(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        raw_action = self._inverse_tanh(action)
        log_prob = self._tanh_log_prob(dist, raw_action, action)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return log_prob, entropy, value

    def act(self, obs: np.ndarray, normalizer: RunningNormalizer, device: torch.device, deterministic: bool) -> np.ndarray:
        obs_norm = normalizer.normalize(np.asarray(obs, dtype=np.float32)[None, :])
        obs_tensor = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)
        with torch.no_grad():
            if deterministic:
                mean = self.actor_mean(obs_tensor)
                action = torch.tanh(mean)[0]
            else:
                action, _, _ = self.sample_action(obs_tensor)
                action = action[0]
        return action.cpu().numpy().astype(np.float32)


@dataclass
class RolloutStep:
    obs: np.ndarray
    action: np.ndarray
    log_prob: float
    reward: float
    done: float
    value: float


class RolloutBuffer:
    def __init__(self) -> None:
        self.steps: list[RolloutStep] = []
        self.advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None

    def add(self, step: RolloutStep) -> None:
        self.steps.append(step)

    def __len__(self) -> int:
        return len(self.steps)

    def clear(self) -> None:
        self.steps.clear()
        self.advantages = None
        self.returns = None

    def compute_returns_and_advantages(self, last_value: float, gamma: float, gae_lambda: float) -> None:
        size = len(self.steps)
        advantages = np.zeros(size, dtype=np.float32)
        values = np.asarray([step.value for step in self.steps], dtype=np.float32)
        rewards = np.asarray([step.reward for step in self.steps], dtype=np.float32)
        dones = np.asarray([step.done for step in self.steps], dtype=np.float32)

        gae = 0.0
        next_value = float(last_value)
        for idx in range(size - 1, -1, -1):
            non_terminal = 1.0 - dones[idx]
            delta = rewards[idx] + gamma * next_value * non_terminal - values[idx]
            gae = delta + gamma * gae_lambda * non_terminal * gae
            advantages[idx] = gae
            next_value = values[idx]

        self.advantages = advantages
        self.returns = advantages + values

    def as_tensors(self, normalizer: RunningNormalizer, device: torch.device) -> dict[str, torch.Tensor]:
        obs = np.vstack([step.obs for step in self.steps]).astype(np.float32)
        actions = np.vstack([step.action for step in self.steps]).astype(np.float32)
        log_probs = np.asarray([step.log_prob for step in self.steps], dtype=np.float32)
        values = np.asarray([step.value for step in self.steps], dtype=np.float32)
        assert self.advantages is not None and self.returns is not None
        adv = self.advantages.astype(np.float32)
        adv = (adv - adv.mean()) / max(1e-6, adv.std())
        obs_norm = normalizer.normalize(obs)
        return {
            "obs": torch.as_tensor(obs_norm, dtype=torch.float32, device=device),
            "actions": torch.as_tensor(actions, dtype=torch.float32, device=device),
            "log_probs": torch.as_tensor(log_probs, dtype=torch.float32, device=device),
            "values": torch.as_tensor(values, dtype=torch.float32, device=device),
            "advantages": torch.as_tensor(adv, dtype=torch.float32, device=device),
            "returns": torch.as_tensor(self.returns.astype(np.float32), dtype=torch.float32, device=device),
        }


def save_checkpoint(
    path: Path,
    model: PPOActorCritic,
    optimizer: torch.optim.Optimizer,
    normalizer: RunningNormalizer,
    metadata: dict,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "normalizer": {
            "count": normalizer.count,
            "mean": normalizer.mean.tolist(),
            "m2": normalizer.m2.tolist(),
            "std": normalizer.std.tolist(),
        },
        "metadata": metadata,
    }
    torch.save(payload, path)


def load_normalizer_stats(normalizer: RunningNormalizer, stats: dict[str, object]) -> None:
    normalizer.count = float(stats["count"])
    normalizer.mean = np.asarray(stats["mean"], dtype=np.float64)
    normalizer.m2 = np.asarray(stats["m2"], dtype=np.float64)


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
        ax.set_title("PPO Training Episode Returns")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / "training_returns.png", dpi=160)
        plt.close(fig)

    if not update_df.empty:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True)
        axes[0].plot(update_df["update_index"], update_df["policy_loss"], label="policy_loss", color="#0a7ea4")
        axes[0].plot(update_df["update_index"], update_df["value_loss"], label="value_loss", color="#0b6e4f")
        axes[0].plot(update_df["update_index"], update_df["entropy"], label="entropy", color="#c84c09")
        axes[0].grid(alpha=0.25)
        axes[0].legend(frameon=False, ncol=3)
        axes[0].set_title("PPO Loss Curves")
        axes[1].plot(update_df["update_index"], update_df["approx_kl"], label="approx_kl", color="#5c2e91")
        axes[1].plot(update_df["update_index"], update_df["clip_fraction"], label="clip_fraction", color="#444444")
        axes[1].grid(alpha=0.25)
        axes[1].legend(frameon=False, ncol=2)
        axes[1].set_xlabel("Update")
        fig.tight_layout()
        fig.savefig(output_dir / "ppo_losses.png", dpi=160)
        plt.close(fig)

    if not eval_df.empty:
        fig, ax = plt.subplots(figsize=(9.6, 4.8))
        for policy_name, frame in eval_df.groupby("policy"):
            if policy_name.startswith("ppo"):
                ax.plot(frame["timesteps"], frame["mean_return"], marker="o", label=policy_name)
        for policy_name, frame in eval_df.groupby("policy"):
            if policy_name in {"zero", "rule"}:
                ax.axhline(frame["mean_return"].iloc[0], linestyle="--", linewidth=1.4, label=f"{policy_name}_baseline")
        ax.set_title("Validation Return During PPO Training")
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Mean return")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / "eval_returns.png", dpi=160)
        plt.close(fig)


def run_update(
    model: PPOActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    minibatch_size: int,
    update_epochs: int,
    clip_coef: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
) -> list[dict[str, float]]:
    total_size = batch["obs"].shape[0]
    rows: list[dict[str, float]] = []
    for _ in range(update_epochs):
        indices = torch.randperm(total_size, device=batch["obs"].device)
        for start in range(0, total_size, minibatch_size):
            mb_idx = indices[start:start + minibatch_size]
            obs = batch["obs"][mb_idx]
            actions = batch["actions"][mb_idx]
            old_log_probs = batch["log_probs"][mb_idx]
            advantages = batch["advantages"][mb_idx]
            returns = batch["returns"][mb_idx]

            new_log_probs, entropy, values = model.evaluate_actions(obs, actions)
            log_ratio = new_log_probs - old_log_probs
            ratio = log_ratio.exp()
            clipped_ratio = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
            value_loss = F.mse_loss(values, returns)
            entropy_mean = entropy.mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_mean

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            clip_fraction = ((ratio - 1.0).abs() > clip_coef).float().mean()
            approx_kl = (old_log_probs - new_log_probs).mean()
            rows.append(
                {
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy_mean.item()),
                    "approx_kl": float(approx_kl.item()),
                    "clip_fraction": float(clip_fraction.item()),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an MLP-based PPO agent for the DC-H2 environment.")
    parser.add_argument("--dataset", default=str(BASE_DIR / "package" / "dataset_B302_1 2026.01.15.csv"))
    parser.add_argument("--output_dir", default=str(BASE_DIR / "ppo_outputs"))
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--total_timesteps", type=int, default=40000)
    parser.add_argument("--rollout_steps", type=int, default=2048)
    parser.add_argument("--update_epochs", type=int, default=8)
    parser.add_argument("--minibatch_size", type=int, default=512)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_coef", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.002)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--reward_scale", type=float, default=1e-3)
    parser.add_argument("--eval_interval", type=int, default=4096)
    args = parser.parse_args()

    set_global_seed(args.seed)
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "datasets"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset_csv = Path(args.dataset)
    scenario_csv = data_dir / "rl_scenarios.csv"

    print("Generating scenario dataset...", flush=True)
    generate_scenarios(scenario_csv, dataset_csv, args.episodes, args.seed)

    library = ScenarioLibrary(scenario_csv, dataset_csv)
    split_ids = split_episode_ids(library.episode_ids, args.seed, args.train_ratio, args.val_ratio)
    save_json(output_dir / "episode_splits.json", split_ids)

    train_env = ScenarioSamplerEnv(library, split_ids["train"], sample_mode="random", seed=args.seed)
    val_env = ScenarioSamplerEnv(library, split_ids["val"], sample_mode="sequential", seed=args.seed + 1)
    test_env = ScenarioSamplerEnv(library, split_ids["test"], sample_mode="sequential", seed=args.seed + 2)

    obs_dim = train_env.obs_dim
    action_dim = train_env.action_dim
    normalizer = RunningNormalizer(obs_dim)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PPOActorCritic(obs_dim=obs_dim, action_dim=action_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    training_rows: list[dict[str, float | int]] = []
    update_rows: list[dict[str, float | int]] = []
    eval_rows: list[dict[str, float | int]] = []
    constraint_tracker = {
        "objective_cost": 0.0,
        "constraint_penalty": 0.0,
        "heat_shortfall_penalty": 0.0,
        "green_penalty": 0.0,
        "steps": 0,
    }

    def rule_policy(obs_input: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return simple_rule_policy(obs_input, val_env)

    rule_val_summary, _ = evaluate_policy("rule", val_env, split_ids["val"], rule_policy)
    eval_rows.append(
        {
            "timesteps": 0,
            "policy": "rule",
            "mean_return": float(rule_val_summary["return"].mean()),
            "mean_cost_proxy": float(rule_val_summary["cost_proxy"].mean()),
        }
    )

    def zero_policy(_obs: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return np.zeros(action_dim, dtype=np.float32)

    zero_val_summary, _ = evaluate_policy("zero", val_env, split_ids["val"], zero_policy)
    eval_rows.append(
        {
            "timesteps": 0,
            "policy": "zero",
            "mean_return": float(zero_val_summary["return"].mean()),
            "mean_cost_proxy": float(zero_val_summary["cost_proxy"].mean()),
        }
    )

    obs, info = train_env.reset(seed=args.seed)
    normalizer.update_batch(obs[None, :])
    episode_return = 0.0
    episode_index = 0
    update_index = 0
    best_val_return = -float("inf")
    best_model_state: dict[str, torch.Tensor] | None = None
    best_optimizer_state: dict | None = None
    best_norm_stats: dict[str, object] | None = None

    rollout_buffer = RolloutBuffer()

    for step in range(1, args.total_timesteps + 1):
        obs_norm = normalizer.normalize(obs[None, :])
        obs_tensor = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)
        with torch.no_grad():
            action_tensor, log_prob_tensor, value_tensor = model.sample_action(obs_tensor)
        action = action_tensor[0].cpu().numpy().astype(np.float32)
        log_prob = float(log_prob_tensor[0].cpu().item())
        value = float(value_tensor[0].cpu().item())

        next_obs, reward, terminated, truncated, info = train_env.step(action)
        done = bool(terminated or truncated)
        normalizer.update_batch(np.vstack([obs, next_obs]))

        rollout_buffer.add(
            RolloutStep(
                obs=np.asarray(obs, dtype=np.float32),
                action=np.asarray(action, dtype=np.float32),
                log_prob=log_prob,
                reward=float(reward) * args.reward_scale,
                done=float(done),
                value=value,
            )
        )

        episode_return += float(reward)
        constraint_tracker["objective_cost"] += float(info.get("objective_cost", 0.0))
        constraint_tracker["constraint_penalty"] += float(info.get("constraint_penalty", 0.0))
        constraint_tracker["heat_shortfall_penalty"] += float(info.get("heat_shortfall_penalty", 0.0))
        constraint_tracker["green_penalty"] += float(info.get("green_penalty", 0.0))
        constraint_tracker["steps"] += 1
        obs = next_obs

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

        if len(rollout_buffer) >= args.rollout_steps:
            with torch.no_grad():
                if done:
                    last_value = 0.0
                else:
                    obs_norm = normalizer.normalize(obs[None, :])
                    obs_tensor = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)
                    last_value = float(model.critic(obs_tensor)[0, 0].cpu().item())

            rollout_buffer.compute_returns_and_advantages(last_value, args.gamma, args.gae_lambda)
            batch = rollout_buffer.as_tensors(normalizer, device)
            metrics_rows = run_update(
                model=model,
                optimizer=optimizer,
                batch=batch,
                minibatch_size=args.minibatch_size,
                update_epochs=args.update_epochs,
                clip_coef=args.clip_coef,
                ent_coef=args.ent_coef,
                vf_coef=args.vf_coef,
                max_grad_norm=args.max_grad_norm,
            )
            for metrics in metrics_rows:
                update_index += 1
                metrics["update_index"] = update_index
                metrics["timesteps"] = step
                update_rows.append(metrics)
            rollout_buffer.clear()

        if step % args.eval_interval == 0 or step == args.total_timesteps:
            def ppo_policy(current_obs: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
                return model.act(current_obs, normalizer, device, deterministic=True)

            val_summary, _ = evaluate_policy("ppo_val", val_env, split_ids["val"], ppo_policy)
            mean_return = float(val_summary["return"].mean())
            mean_cost_proxy = float(val_summary["cost_proxy"].mean())
            eval_rows.append(
                {
                    "timesteps": step,
                    "policy": "ppo_val",
                    "mean_return": mean_return,
                    "mean_cost_proxy": mean_cost_proxy,
                }
            )
            print(f"eval step={step} mean_return={mean_return:.3f} mean_cost={mean_cost_proxy:.3f}", flush=True)
            if mean_return > best_val_return:
                best_val_return = mean_return
                best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_optimizer_state = optimizer.state_dict()
                best_norm_stats = {
                    "count": normalizer.count,
                    "mean": normalizer.mean.copy(),
                    "m2": normalizer.m2.copy(),
                }
                save_checkpoint(
                    output_dir / "best_ppo_model.pt",
                    model,
                    optimizer,
                    normalizer,
                    {"timesteps": step, "best_val_return": best_val_return},
                )

    episode_df = pd.DataFrame(training_rows)
    update_df = pd.DataFrame(update_rows)
    eval_df = pd.DataFrame(eval_rows)
    episode_df.to_csv(output_dir / "training_episode_returns.csv", index=False)
    update_df.to_csv(output_dir / "update_history.csv", index=False)
    eval_df.to_csv(output_dir / "eval_history.csv", index=False)

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    if best_optimizer_state is not None:
        optimizer.load_state_dict(best_optimizer_state)
    if best_norm_stats is not None:
        load_normalizer_stats(normalizer, best_norm_stats)

    def ppo_test_policy(current_obs: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return model.act(current_obs, normalizer, device, deterministic=True)

    ppo_test_summary, ppo_test_trace = evaluate_policy("ppo_test", test_env, split_ids["test"], ppo_test_policy)

    def rule_test_policy(obs_input: np.ndarray, _episode_id: int, _step: int) -> np.ndarray:
        return simple_rule_policy(obs_input, test_env)

    rule_test_summary, rule_test_trace = evaluate_policy("rule", test_env, split_ids["test"], rule_test_policy)
    zero_test_summary, zero_test_trace = evaluate_policy("zero", test_env, split_ids["test"], zero_policy)

    summary_df = pd.concat(
        [
            ppo_test_summary.assign(split="test"),
            rule_test_summary.assign(split="test"),
            zero_test_summary.assign(split="test"),
        ],
        ignore_index=True,
    )
    summary_df.to_csv(output_dir / "policy_episode_summary.csv", index=False)

    trace_df = pd.concat([ppo_test_trace, rule_test_trace, zero_test_trace], ignore_index=True)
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
        "rollout_steps": args.rollout_steps,
        "update_epochs": args.update_epochs,
        "minibatch_size": args.minibatch_size,
        "best_val_return": best_val_return,
        "test_mean_return": float(ppo_test_summary["return"].mean()),
        "test_mean_cost_proxy": float(ppo_test_summary["cost_proxy"].mean()),
        "test_rule_mean_return": float(rule_test_summary["return"].mean()),
        "test_zero_mean_return": float(zero_test_summary["return"].mean()),
    }
    save_json(output_dir / "metrics.json", final_metrics)
    save_checkpoint(output_dir / "final_ppo_model.pt", model, optimizer, normalizer, final_metrics)

    print(f"saved_to={output_dir}", flush=True)


if __name__ == "__main__":
    main()
