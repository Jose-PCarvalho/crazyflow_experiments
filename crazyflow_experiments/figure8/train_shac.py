"""Short-horizon actor-critic training for Crazyflow's figure-eight task.

Uses the local core.agents.shac_agent.Agent (both f57b3ee and main APIs).
Algorithm reference: https://github.com/yufei4hua/rl_diffsim/tree/f57b3eea267e89d0d01bfc98632db3aa10810d73/rl_diffsim/shac
The current critic supplies the bootstrap; no separate target critic is used.
"""
from __future__ import annotations

import os
os.environ.setdefault("SCIPY_ARRAY_API", "1")

import argparse
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import crazyflow  # Configure the SciPy backend before importing the RL modules.
import jax
import jax.numpy as jnp
import numpy as np
import optax

from crazyflow_experiments.core.agents.shac_agent import Agent
from crazyflow_experiments.core.envs.wrappers import RecordData
from crazyflow_experiments.figure8 import MODEL_DIR
from crazyflow_experiments.figure8 import train_bptt, train_ppo


@dataclass(frozen=True)
class SHACConfig:
    num_envs: int = 32
    horizon: int = 48
    steps: int = 800_000
    actor_lr: float = 1e-2
    critic_lr: float = 8e-4
    gamma: float = 0.96
    td_lambda: float = 0.95
    critic_epochs: int = 5
    minibatches: int = 16
    hidden_size: int = 32
    max_grad_norm: float = 1.0
    value_clip: float = 0.6
    anneal: bool = True

    @property
    def batch_size(self):
        return self.num_envs * self.horizon

    @property
    def iterations(self):
        return self.steps // self.batch_size


def make_env(preset, reward_preset, num_envs, device, evaluation=False):
    """Reuse the task's native reward, observations and action wrappers."""
    if reward_preset == "ppo":
        args = train_ppo.Args.create(preset=preset)
        return train_ppo.make_jitted_envs(
            num_envs=num_envs, coefs=train_ppo.reward_coefs(args),
            jax_device=device, reset_rotor=True, dr_scale=0.0,
        )
    args = train_bptt.Args.create(preset=preset)
    return train_bptt.make_jitted_envs(
        num_envs=num_envs, coefs=train_bptt.reward_coefs(args),
        jax_device=device, reset_rotor=evaluation,
    )


def make_agent(cfg, env, key):
    actor_lr, critic_lr = cfg.actor_lr, cfg.critic_lr
    if cfg.anneal:
        actor_lr = optax.linear_schedule(actor_lr, 0.0, cfg.iterations)
        critic_lr = optax.linear_schedule(
            critic_lr, 0.0, cfg.iterations * cfg.critic_epochs * cfg.minibatches
        )
    # Both source versions default to initial log std = -1. The old version
    # expects a vector when explicitly supplied, so leave that default alone.
    return Agent.create(
        key=key, obs_dim=env.single_observation_space.shape[0],
        act_dim=env.single_action_space.shape[0], hidden_size=cfg.hidden_size,
        actor_lr=actor_lr, critic_lr=critic_lr,
    )


def cut_reset_gradients(tree, done):
    """Detach reset worlds without changing any forward values.

    Crazyflow's floating per-world state leaves have leading axis num_envs.
    Scalars, global non-batched parameters, counters and PRNG keys are unchanged.
    This also detaches differentiable wrapper history at episode boundaries.
    """
    def cut(x):
        if (hasattr(x, "dtype") and hasattr(x, "ndim") and x.ndim > 0
                and x.shape[0] == done.shape[0]
                and jnp.issubdtype(x.dtype, jnp.inexact)):
            mask = done.reshape((done.shape[0],) + (1,) * (x.ndim - 1))
            return jnp.where(mask, jax.lax.stop_gradient(x), x)
        return x
    return jax.tree_util.tree_map(cut, tree)


def td_lambda_targets(rewards, terminated, done, next_values, gamma, lam):
    """Finite-horizon TD(lambda), with no leakage across episode boundaries."""
    def backward(future, transition):
        reward, terminal, boundary, next_v = transition
        continuation = jnp.where(boundary, next_v, future)
        target = reward + gamma * jnp.where(
            terminal, 0.0, (1.0 - lam) * next_v + lam * continuation
        )
        return target, target
    _, targets = jax.lax.scan(
        backward, next_values[-1], (rewards, terminated, done, next_values),
        reverse=True,
    )
    return jax.lax.stop_gradient(targets)


def make_train_fn(cfg):
    """Build a single compiled training loop; no host work in the hot path."""
    n, h = cfg.num_envs, cfg.horizon
    mb = cfg.batch_size // cfg.minibatches

    def iteration(carry, _):
        env, agent, obs, key, episode_return = carry
        critic_params = agent.critic_states.params

        def actor_objective(actor_params):
            def rollout_step(state, t):
                env, obs, key, discounts, ep_ret = state
                (action, _, _), key = agent.get_action_sample(actor_params, obs, key)
                old_value = agent.get_value(critic_params, obs).reshape((n,))
                env, (next_obs, reward, terminated, truncated, info) = env.step(env, action)
                reward = reward.reshape((n,))
                terminated = terminated.reshape((n,))
                done = terminated | truncated.reshape((n,))

                # The returned next_obs may already be a reset observation.
                # final_obs is the actual successor before the automatic reset.
                successor = jnp.where(done[:, None], info["final_obs"], next_obs)
                # No bootstrap at a true terminal. Avoid evaluating its invalid state.
                successor = jnp.where(terminated[:, None], 0.0, successor)
                next_value = agent.get_value(critic_params, successor).reshape((n,))
                next_value = jnp.where(terminated, 0.0, next_value)

                # Bootstrap at truncations and at the final rollout step.
                # The critic's input gradient must remain in the actor objective.
                boundary = done | (t == h - 1)
                bonus = jnp.where(boundary, cfg.gamma * next_value, 0.0)
                contribution = discounts * (reward + bonus)
                discounts = jnp.where(done, 1.0, discounts * cfg.gamma)

                ep_ret = ep_ret + reward
                completed = jnp.where(done, ep_ret, 0.0)
                ep_ret = jnp.where(done, 0.0, ep_ret)
                data = (obs, reward, terminated, done, old_value, next_value,
                        contribution, completed)
                env, next_obs = cut_reset_gradients((env, next_obs), done)
                return (env, next_obs, key, discounts, ep_ret), data

            initial = (env, obs, key, jnp.ones((n,), dtype=obs.dtype), episode_return)
            (next_env, next_obs, next_key, _, ep_ret), data = jax.lax.scan(
                rollout_step, initial, jnp.arange(h)
            )
            loss = -jnp.mean(data[6])
            return loss, (next_env, next_obs, next_key, ep_ret, data)

        (actor_loss, (env, obs, key, episode_return, data)), grads = jax.value_and_grad(
            actor_objective, has_aux=True
        )(agent.actor_states.params)

        # Explicit clipping works with both versions of shac_agent.py.
        grad_norm = optax.global_norm(grads)
        factor = jnp.minimum(1.0, cfg.max_grad_norm / (grad_norm + 1e-8))
        grads = jax.tree_util.tree_map(lambda g: g * factor, grads)
        agent = agent.replace(actor_states=agent.actor_states.apply_gradients(grads=grads))

        observations, rewards, terminated, done, values, next_values, _, completed = (
            jax.tree_util.tree_map(jax.lax.stop_gradient, data)
        )
        targets = td_lambda_targets(rewards, terminated, done, next_values,
                                    cfg.gamma, cfg.td_lambda)
        flat_obs = observations.reshape((cfg.batch_size, -1))
        flat_targets = targets.reshape((cfg.batch_size,))
        flat_values = values.reshape((cfg.batch_size,))

        def critic_epoch(state, _):
            critic_state, key = state
            key, subkey = jax.random.split(key)
            indices = jax.random.permutation(subkey, cfg.batch_size).reshape((cfg.minibatches, mb))

            def update_minibatch(critic_state, ids):
                def critic_loss(params):
                    value = agent.get_value(params, flat_obs[ids]).reshape((mb,))
                    error = (value - flat_targets[ids]) ** 2
                    if cfg.value_clip > 0:
                        clipped = flat_values[ids] + jnp.clip(
                            value - flat_values[ids], -cfg.value_clip, cfg.value_clip
                        )
                        error = jnp.maximum(error, (clipped - flat_targets[ids]) ** 2)
                    return 0.5 * jnp.mean(error)
                loss, grad = jax.value_and_grad(critic_loss)(critic_state.params)
                return critic_state.apply_gradients(grads=grad), loss

            critic_state, losses = jax.lax.scan(update_minibatch, critic_state, indices)
            return (critic_state, key), jnp.mean(losses)

        (critic_state, key), critic_losses = jax.lax.scan(
            critic_epoch, (agent.critic_states, key), None, length=cfg.critic_epochs
        )
        agent = agent.replace(critic_states=critic_state)
        metrics = {
            "actor_loss": actor_loss, "critic_loss": jnp.mean(critic_losses),
            "actor_grad_norm": grad_norm, "mean_step_reward": jnp.mean(rewards),
            "completed_episodes": jnp.sum(done), "episode_return_sum": jnp.sum(completed),
        }
        return (env, agent, obs, key, episode_return), metrics

    @jax.jit
    def train(carry):
        return jax.lax.scan(iteration, carry, None, length=cfg.iterations)
    return train


def evaluate(agent, preset, reward_preset, device, seed, n_eval, render):
    """Same single-world deterministic evaluation and RecordData RMSE as PPO/BPTT."""
    env = RecordData.create(make_env(preset, reward_preset, 1, device, evaluation=True))
    returns, lengths = [], []
    try:
        for i in range(n_eval):
            env, (obs, _) = env.reset(env, seed=seed + i + 1)
            total, length = 0.0, 0
            while True:
                action = agent.get_action_mean(agent.actor_states.params, obs)
                env, (obs, reward, terminated, truncated, _) = env.step(env, action)
                total += float(np.asarray(reward).item())
                length += 1
                if render:
                    env.render()
                if bool(np.asarray(terminated | truncated).item()):
                    break
            returns.append(total)
            lengths.append(length)
        rmse = float(env.calc_rmse()) * 1000.0
        print(f"Eval Mean Reward: {np.mean(returns):.2f}, RMSE: {rmse:.3f} mm, "
              f"Mean episode length: {np.mean(lengths):.1f}", flush=True)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=["10s", "5_5s"], default="5_5s")
    p.add_argument("--reward-preset", choices=["ppo", "bptt"], default="ppo")
    p.add_argument("--device", choices=["gpu", "cpu"], default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=800_000)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument("--actor-lr", type=float, default=SHACConfig.actor_lr)
    p.add_argument("--critic-lr", type=float, default=8e-4)
    p.add_argument("--gamma", type=float, default=0.96)
    p.add_argument("--td-lambda", type=float, default=0.95)
    p.add_argument("--critic-epochs", type=int, default=SHACConfig.critic_epochs)
    p.add_argument("--minibatches", type=int, default=16)
    p.add_argument("--hidden-size", type=int, default=32)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--value-clip", type=float, default=0.6, help="0 disables clipping")
    p.add_argument("--no-anneal", action="store_true")
    p.add_argument("--n-eval", type=int, default=1)
    p.add_argument("--render", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", type=Path, default=None)
    cli = p.parse_args()

    cfg = SHACConfig(**{k: getattr(cli, k) for k in SHACConfig.__dataclass_fields__
                       if k != "anneal"}, anneal=not cli.no_anneal)
    if min(cfg.num_envs, cfg.horizon, cfg.minibatches, cfg.critic_epochs,
           cfg.hidden_size) < 1:
        p.error("environment, horizon, minibatch, epoch and network sizes must be positive")
    if cfg.iterations < 1 or cfg.batch_size % cfg.minibatches:
        p.error("need at least one rollout and a batch divisible by minibatches")
    if not (0 <= cfg.gamma <= 1 and 0 <= cfg.td_lambda <= 1):
        p.error("gamma and td-lambda must be in [0, 1]")
    if cfg.max_grad_norm <= 0 or cfg.value_clip < 0 or min(cfg.actor_lr, cfg.critic_lr) <= 0:
        p.error("invalid learning rate or clipping threshold")
    if cli.n_eval < 0 or (cli.eval_only and cli.n_eval == 0):
        p.error("invalid number of evaluation episodes")

    duration = "5.5" if cli.preset == "5_5s" else "10"
    checkpoint = cli.checkpoint or (MODEL_DIR / f"shac_f8_{duration}s_{cli.reward_preset}_seed{cli.seed}.ckpt")
    device = jax.devices(cli.device)[0]
    print("Device:", device, flush=True)

    with jax.default_device(device):
        init_key, key = jax.random.split(jax.random.PRNGKey(cli.seed))
        if cli.eval_only:
            with checkpoint.open("rb") as f:
                saved = pickle.load(f)  # Only load trusted local checkpoints.
            if (saved["preset"], saved["reward_preset"]) != (cli.preset, cli.reward_preset):
                p.error("checkpoint and requested task presets differ")
            from dataclasses import replace
            cfg = replace(cfg, hidden_size=saved["hidden_size"])
            env = make_env(cli.preset, cli.reward_preset, 1, cli.device, evaluation=True)
            agent = make_agent(cfg, env, init_key)
            env.close()
            agent = agent.replace(
                actor_states=agent.actor_states.replace(params=saved["actor"]),
                critic_states=agent.critic_states.replace(params=saved["critic"]),
            )
        else:
            env = make_env(cli.preset, cli.reward_preset, cfg.num_envs, cli.device)
            agent = make_agent(cfg, env, init_key)
            env, (obs, _) = env.reset(env, seed=cli.seed)
            carry = (env, agent, obs, key, jnp.zeros((cfg.num_envs,), dtype=obs.dtype))
            jax.block_until_ready(carry)
            total_steps = cfg.iterations * cfg.batch_size
            print(f"Training {total_steps:,} transitions; {cfg.num_envs} worlds, "
                  f"horizon {cfg.horizon}, {cfg.iterations} actor updates", flush=True)
            print("Compiling training loop...", flush=True)
            start = time.perf_counter()
            compiled = make_train_fn(cfg).lower(carry).compile()
            compile_time = time.perf_counter() - start
            print(f"Compilation: {compile_time:.3f} s", flush=True)

            start = time.perf_counter()
            result, logs = compiled(carry)
            jax.block_until_ready((result, logs))
            training_time = time.perf_counter() - start
            env, agent, _, _, _ = result
            print(f"Training: {training_time:.3f} s | {total_steps / training_time:,.0f} steps/s", flush=True)
            env.close()

            logs = jax.device_get(logs)
            finite_keys = ("actor_loss", "critic_loss", "actor_grad_norm", "mean_step_reward", "episode_return_sum")
            bad = ~np.logical_and.reduce([np.isfinite(logs[k]) for k in finite_keys])
            if np.any(bad):
                first = int(np.flatnonzero(bad)[0]) + 1
                raise FloatingPointError(f"Non-finite training metrics at iteration {first}; checkpoint not saved")
            for params in (agent.actor_states.params, agent.critic_states.params):
                if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params)):
                    raise FloatingPointError("Non-finite model parameters; checkpoint not saved")

            for indices in np.array_split(np.arange(cfg.iterations), min(10, cfg.iterations)):
                episodes = int(logs["completed_episodes"][indices].sum())
                reward = (logs["episode_return_sum"][indices].sum() / episodes if episodes else None)
                reward_str = f"{reward:.2f}" if reward is not None else "n/a (no completed episodes)"
                print(f"Steps {(int(indices[-1]) + 1) * cfg.batch_size:>9,} | "
                      f"Train episode return {reward_str} | "
                      f"Critic loss {logs['critic_loss'][indices].mean():.4f} | "
                      f"Actor grad norm {logs['actor_grad_norm'][indices].mean():.4f}")

            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint.open("wb") as f:
                pickle.dump({"actor": jax.device_get(agent.actor_states.params),
                             "critic": jax.device_get(agent.critic_states.params),
                             "hidden_size": cfg.hidden_size, "preset": cli.preset,
                             "reward_preset": cli.reward_preset, "seed": cli.seed,
                             "config": vars(cfg)}, f)
            print(f"Checkpoint: {checkpoint}", flush=True)

        if cli.n_eval:
            evaluate(agent, cli.preset, cli.reward_preset, cli.device, cli.seed, cli.n_eval, cli.render)


if __name__ == "__main__":
    main()
