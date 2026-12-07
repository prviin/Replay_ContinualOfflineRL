from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import minari
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .data import StateNormalizer


@dataclass
class IQLConfig:
    """Training hyperparameters shared across stages."""

    steps_per_stage: int = 50000
    batch_size: int = 256
    hidden_dim: int = 256
    discount: float = 0.99
    expectile: float = 0.7
    temperature: float = 3.0
    max_advantage_weight: float = 100.0
    tau: float = 0.005
    learning_rate: float = 0.0003


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = MLP(obs_dim + action_dim, 1, hidden_dim)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((state, action), dim=-1))


class ValueNetwork(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = MLP(obs_dim, 1, hidden_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class SquashedGaussianPolicy(nn.Module):
    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def distribution_parameters(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(state)
        mean = self.mean_head(hidden)
        log_std = torch.clamp(
            self.log_std_head(hidden), self.LOG_STD_MIN, self.LOG_STD_MAX
        )
        return (mean, log_std)

    def log_prob(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        (mean, log_std) = self.distribution_parameters(state)
        distribution = Normal(mean, log_std.exp())
        bounded_action = torch.clamp(action, -0.999999, 0.999999)
        raw_action = torch.atanh(bounded_action)
        log_prob = distribution.log_prob(raw_action)
        log_prob -= torch.log(1.0 - bounded_action.pow(2) + 1e-06)
        return log_prob.sum(dim=-1, keepdim=True)

    @torch.no_grad()
    def deterministic_action(self, state: torch.Tensor) -> torch.Tensor:
        (mean, _) = self.distribution_parameters(state)
        return torch.tanh(mean)


def expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    weights = torch.where(diff > 0, expectile, 1.0 - expectile)
    return (weights * diff.pow(2)).mean()


@torch.no_grad()
def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    for source_parameter, target_parameter in zip(
        source.parameters(), target.parameters()
    ):
        target_parameter.data.mul_(1.0 - tau)
        target_parameter.data.add_(tau * source_parameter.data)


class IQLAgent:
    """IQL actor, twin critics, value network, and persistent optimizer state."""

    def __init__(
        self, obs_dim: int, action_dim: int, config: IQLConfig, device: torch.device
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config
        self.device = device
        self.q1 = QNetwork(obs_dim, action_dim, config.hidden_dim).to(device)
        self.q2 = QNetwork(obs_dim, action_dim, config.hidden_dim).to(device)
        self.target_q1 = copy.deepcopy(self.q1).to(device)
        self.target_q2 = copy.deepcopy(self.q2).to(device)
        self.value = ValueNetwork(obs_dim, config.hidden_dim).to(device)
        self.actor = SquashedGaussianPolicy(obs_dim, action_dim, config.hidden_dim).to(
            device
        )
        self._create_optimizers()

    def _create_optimizers(self) -> None:
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=self.config.learning_rate,
        )
        self.value_optimizer = torch.optim.Adam(
            self.value.parameters(), lr=self.config.learning_rate
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.config.learning_rate
        )

    def reset_optimizers(self) -> None:
        self._create_optimizers()

    def _normalized(
        self,
        batch: dict[str, torch.Tensor],
        normalizer_mean: torch.Tensor,
        normalizer_std: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            (batch["state"] - normalizer_mean) / normalizer_std,
            (batch["next_state"] - normalizer_mean) / normalizer_std,
        )

    def _actor_loss(
        self,
        batch: dict[str, torch.Tensor],
        normalizer_mean: torch.Tensor,
        normalizer_std: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (state, _) = self._normalized(batch, normalizer_mean, normalizer_std)
        action = batch["action"]
        with torch.no_grad():
            q_min = torch.minimum(
                self.target_q1(state, action), self.target_q2(state, action)
            )
            advantage = q_min - self.value(state)
            weights = torch.clamp(
                torch.exp(self.config.temperature * advantage),
                max=self.config.max_advantage_weight,
            )
        actor_loss = -(weights * self.actor.log_prob(state, action)).mean()
        return (actor_loss, advantage, weights)

    def train_step(
        self,
        batch: dict[str, torch.Tensor],
        normalizer_mean: torch.Tensor,
        normalizer_std: torch.Tensor,
    ) -> dict[str, float]:
        cfg = self.config
        (state, next_state) = self._normalized(batch, normalizer_mean, normalizer_std)
        action = batch["action"]
        reward = batch["reward"]
        terminated = batch["terminated"]
        with torch.no_grad():
            target_q = torch.minimum(
                self.target_q1(state, action), self.target_q2(state, action)
            )
        value = self.value(state)
        value_loss = expectile_loss(target_q - value, cfg.expectile)
        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        self.value_optimizer.step()
        with torch.no_grad():
            q_target = reward + cfg.discount * (1.0 - terminated) * self.value(
                next_state
            )
        q1_loss = (self.q1(state, action) - q_target).pow(2).mean()
        q2_loss = (self.q2(state, action) - q_target).pow(2).mean()
        q_loss = q1_loss + q2_loss
        self.q_optimizer.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_optimizer.step()
        (actor_loss, advantage, weights) = self._actor_loss(
            batch, normalizer_mean, normalizer_std
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        soft_update(self.q1, self.target_q1, cfg.tau)
        soft_update(self.q2, self.target_q2, cfg.tau)
        quantiles = (
            torch.quantile(
                advantage.detach().float().reshape(-1),
                torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=advantage.device),
            )
            .cpu()
            .tolist()
        )
        return {
            **dict(
                zip(
                    (
                        "advantage_q05",
                        "advantage_q25",
                        "advantage_median",
                        "advantage_q75",
                        "advantage_q95",
                    ),
                    quantiles,
                )
            ),
            "advantage_weight_clipped_fraction": float(
                (weights >= cfg.max_advantage_weight).float().mean().cpu()
            ),
            "value_loss": float(value_loss.detach().cpu()),
            "q_loss": float(q_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "advantage_mean": float(advantage.mean().detach().cpu()),
            "advantage_weight_mean": float(weights.mean().detach().cpu()),
            "q_target_mean": float(q_target.mean().detach().cpu()),
            "reward_mean": float(reward.mean().detach().cpu()),
        }

    def actor_gradient_vector(
        self,
        batch: dict[str, torch.Tensor],
        normalizer_mean: torch.Tensor,
        normalizer_std: torch.Tensor,
    ) -> torch.Tensor:
        self.actor_optimizer.zero_grad(set_to_none=True)
        (loss, _, _) = self._actor_loss(batch, normalizer_mean, normalizer_std)
        loss.backward()
        vector = torch.cat(
            [parameter.grad.detach().flatten() for parameter in self.actor.parameters()]
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        return vector

    def checkpoint_dict(self) -> dict:
        return {
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "target_q1": self.target_q1.state_dict(),
            "target_q2": self.target_q2.state_dict(),
            "value": self.value.state_dict(),
            "actor": self.actor.state_dict(),
            "q_optimizer": self.q_optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
        }

    def load_checkpoint_dict(
        self, checkpoint: dict, load_optimizers: bool = True
    ) -> None:
        for name in ("q1", "q2", "target_q1", "target_q2", "value", "actor"):
            getattr(self, name).load_state_dict(checkpoint[name])
        if load_optimizers:
            self.q_optimizer.load_state_dict(checkpoint["q_optimizer"])
            self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])

    def parameter_checksum(self) -> str:
        digest = hashlib.sha256()
        for module in (self.q1, self.q2, self.value, self.actor):
            for parameter in module.parameters():
                digest.update(parameter.detach().cpu().numpy().tobytes())
        return digest.hexdigest()


def save_checkpoint(
    path: Path,
    agent: IQLAgent,
    normalizer: StateNormalizer,
    reward_scale_metadata: dict,
    experiment_metadata: dict,
) -> None:
    checkpoint = {
        **agent.checkpoint_dict(),
        "normalizer_mean": normalizer.mean,
        "normalizer_std": normalizer.std,
        "normalizer_source": normalizer.source,
        "reward_scale_metadata": reward_scale_metadata,
        "experiment": experiment_metadata,
        "parameter_checksum": agent.parameter_checksum(),
        "iql_config": asdict(agent.config),
    }
    torch.save(checkpoint, path)


@torch.no_grad()
def evaluate_policy(
    agent: IQLAgent,
    normalizer_mean: torch.Tensor,
    normalizer_std: torch.Tensor,
    dataset_id: str,
    episodes: int,
    seed: int,
) -> list[dict[str, float | int]]:
    if episodes <= 0:
        return []
    dataset = minari.load_dataset(dataset_id)
    env = dataset.recover_environment(eval_env=True)
    rows: list[dict[str, float | int]] = []
    try:
        for episode_index in range(episodes):
            episode_seed = seed + episode_index
            (observation, _) = env.reset(seed=episode_seed)
            terminated = truncated = False
            episode_return = 0.0
            episode_length = 0
            while not (terminated or truncated):
                state = torch.as_tensor(
                    observation, dtype=torch.float32, device=agent.device
                ).unsqueeze(0)
                state = (state - normalizer_mean) / normalizer_std
                action = agent.actor.deterministic_action(state)
                action_array = action.squeeze(0).cpu().numpy().astype(np.float32)
                action_array = np.clip(
                    action_array, env.action_space.low, env.action_space.high
                )
                (observation, reward, terminated, truncated, _) = env.step(action_array)
                episode_return += float(reward)
                episode_length += 1
            rows.append(
                {
                    "evaluation_episode": episode_index,
                    "evaluation_seed": episode_seed,
                    "return": episode_return,
                    "episode_length": episode_length,
                }
            )
    finally:
        env.close()
    return rows


def summarize_evaluation(rows: list[dict[str, float | int]]) -> dict[str, float]:
    returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
    lengths = np.asarray([row["episode_length"] for row in rows], dtype=np.float64)
    if len(returns) == 0:
        return {
            "return_mean": float("nan"),
            "return_std": float("nan"),
            "return_min": float("nan"),
            "return_max": float("nan"),
            "episode_length_mean": float("nan"),
        }
    return {
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "return_min": float(np.min(returns)),
        "return_max": float(np.max(returns)),
        "episode_length_mean": float(np.mean(lengths)),
    }
