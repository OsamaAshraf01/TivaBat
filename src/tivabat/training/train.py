"""Stable-Baselines3 PPO/SAC training pipeline with L1->L2->L3 curriculum and custom TensorBoard metrics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tivabat.config import TivaBatConfig
from tivabat.envs.tivabat_env import TivaBatEnv


def _require_sb3() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        from stable_baselines3 import PPO, SAC
        from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
    except ImportError as exc:
        raise ImportError(
            "Stable-Baselines3 is required for RL training. On Google Colab, run: pip install -e '.[train]'"
        ) from exc
    return PPO, SAC, BaseCallback, CheckpointCallback, DummyVecEnv, (SubprocVecEnv, VecMonitor)


def make_env_fn(cfg: TivaBatConfig, rank: int, seed: int) -> Callable[[], TivaBatEnv]:
    """Factory creating an independently seeded TivaBatEnv for vectorized rollouts."""

    def _init() -> TivaBatEnv:
        env = TivaBatEnv(cfg.model_copy(deep=True))
        env.reset(seed=seed + rank)
        return env

    return _init


def train_model(
    cfg: TivaBatConfig,
    *,
    resume_from: str | Path | None = None,
    device: str = "auto",
) -> Path:
    """Train a Stage-2 RL controller with PPO or SAC and save checkpoints & best model."""
    PPO, SAC, BaseCallback, CheckpointCallback, DummyVecEnv, (SubprocVecEnv, VecMonitor) = _require_sb3()
    import torch

    out_dir = Path(cfg.training.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(out_dir / "resolved_config.yaml")

    cpu_count = os.cpu_count() or 2
    n_envs = cfg.training.n_envs if cfg.training.n_envs > 0 else min(12, max(1, cpu_count))
    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    vec_env = vec_cls([make_env_fn(cfg, i, cfg.training.seed) for i in range(n_envs)])
    vec_env = VecMonitor(vec_env)

    class CurriculumAndEvalCallback(BaseCallback):
        """Advances L1->L2->L3 curriculum and logs robotics KPIs to TensorBoard."""

        def __init__(self) -> None:
            super().__init__(verbose=1)
            self._current_level = cfg.arena.level
            self._last_eval_step = 0
            self._best_score = -1e9
            self._eval_env = TivaBatEnv(cfg.model_copy(deep=True))

        def _maybe_advance_curriculum(self) -> None:
            if not cfg.training.curriculum_enabled:
                return
            t = self.num_timesteps
            target = "L1"
            if t >= cfg.training.curriculum_l3_timestep:
                target = "L3"
            elif t >= cfg.training.curriculum_l2_timestep:
                target = "L2"

            if target != self._current_level:
                self._current_level = target
                self.training_env.env_method("set_arena_level", target)
                self._eval_env.set_arena_level(target)
                if self.verbose:
                    print(f"[Curriculum] Promoted arena level to {target} at {t:,} timesteps")

        def _run_eval(self) -> None:
            rewards, s3_counts, collisions, dists, speeds, s1_fracs = [], [], [], [], [], []
            for ep in range(cfg.training.n_eval_episodes):
                obs, _ = self._eval_env.reset(seed=cfg.training.seed + 10_000 + ep)
                done = False
                ep_rew = 0.0
                info: dict[str, Any] = {}
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, rew, term, trunc, info = self._eval_env.step(action)
                    ep_rew += float(rew)
                    done = term or trunc
                rewards.append(ep_rew)
                s3_counts.append(info.get("stage3_entries", 0))
                collisions.append(1.0 if info.get("collided", False) else 0.0)
                dists.append(info.get("total_distance_m", 0.0))
                speeds.append(info.get("avg_speed_mps", 0.0))
                s1_fracs.append(info.get("stage1_fraction", 0.0))

            mean_rew = float(np.mean(rewards))
            self.logger.record("eval/mean_reward", mean_rew)
            self.logger.record("eval/collision_rate", float(np.mean(collisions)))
            self.logger.record("eval/stage3_entries_per_ep", float(np.mean(s3_counts)))
            self.logger.record("eval/mean_distance_m", float(np.mean(dists)))
            self.logger.record("eval/mean_speed_mps", float(np.mean(speeds)))
            self.logger.record("eval/stage1_fraction", float(np.mean(s1_fracs)))
            self.logger.record("curriculum/level_idx", {"L1": 1, "L2": 2, "L3": 3}[self._current_level])

            if mean_rew > self._best_score:
                self._best_score = mean_rew
                self.model.save(out_dir / "best_model")

        def _on_step(self) -> bool:
            self._maybe_advance_curriculum()
            if (self.num_timesteps - self._last_eval_step) >= cfg.training.eval_freq:
                self._last_eval_step = self.num_timesteps
                self._run_eval()
            return True

        def _on_training_end(self) -> None:
            self._eval_env.close()

    # Compact Tiva-C-friendly MLP policy architecture
    hidden = list(cfg.training.policy_hidden_sizes)
    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        net_arch=dict(pi=hidden, vf=hidden) if cfg.training.algorithm == "ppo" else hidden,
    )

    algo_cls = PPO if cfg.training.algorithm == "ppo" else SAC
    if resume_from is not None:
        model = algo_cls.load(str(resume_from), env=vec_env, device=device, tensorboard_log=str(out_dir / "tb"))
    elif cfg.training.algorithm == "ppo":
        # Note: SB3 PPO with small MLPs runs fastest on CPU when GPU overhead dominates
        eff_device = "cpu" if device == "auto" else device
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=cfg.training.learning_rate,
            n_steps=cfg.training.n_steps,
            batch_size=cfg.training.batch_size,
            gamma=cfg.training.gamma,
            gae_lambda=cfg.training.gae_lambda,
            ent_coef=cfg.training.ent_coef,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(out_dir / "tb"),
            seed=cfg.training.seed,
            device=eff_device,
            verbose=1,
        )
    else:
        model = SAC(
            "MlpPolicy",
            vec_env,
            learning_rate=cfg.training.learning_rate,
            batch_size=cfg.training.batch_size,
            gamma=cfg.training.gamma,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(out_dir / "tb"),
            seed=cfg.training.seed,
            device=device,
            verbose=1,
        )

    ckpt_cb = CheckpointCallback(
        save_freq=max(1, cfg.training.checkpoint_freq // n_envs),
        save_path=str(out_dir / "checkpoints"),
        name_prefix="tivabat",
    )
    eval_cb = CurriculumAndEvalCallback()

    try:
        model.learn(total_timesteps=cfg.training.total_timesteps, callback=[ckpt_cb, eval_cb], progress_bar=False)
        final_path = out_dir / "final_model"
        model.save(final_path)
    finally:
        vec_env.close()

    return out_dir / "final_model.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TivaBat Stage-2 RL obstacle-avoidance controller.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint .zip to resume from")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device: auto, cpu, cuda")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total_timesteps")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--level", type=str, choices=["L1", "L2", "L3"], default=None, help="Override initial arena level")
    args = parser.parse_args()

    cfg = TivaBatConfig.from_yaml(args.config)
    if args.timesteps is not None:
        cfg.training.total_timesteps = args.timesteps
    if args.output_dir is not None:
        cfg.training.output_dir = args.output_dir
    if args.level is not None:
        cfg.arena.level = args.level  # type: ignore[assignment]

    saved = train_model(cfg, resume_from=args.resume, device=args.device)
    print(f"Training complete. Final model saved to: {saved}")


if __name__ == "__main__":
    main()
