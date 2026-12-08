import os

os.environ["SCIPY_ARRAY_API"] = "1"

import crazyflow

import argparse
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp

from brax.io import model
from brax.training.agents.ppo import train as ppo
from brax.training.agents.ppo import networks

from crazyflow_experiments.core.envs.brax_adapter import (
    CrazyflowBraxEnv,
)

from crazyflow_experiments.figure8.train_ppo import (
    Args,
    make_jitted_envs,
    reward_coefs,
)


    # Match the original network width and activation.
def make_network_factory(args):
    return partial(
        networks.make_ppo_networks,
        policy_hidden_layer_sizes=(args.hidden_size,) * 2,
        value_hidden_layer_sizes=(args.hidden_size,) * 2,
        activation=jax.nn.relu,
        distribution_type="normal",
        noise_std_type="log",
        state_dependent_std=False,
        init_noise_std=float(jnp.exp(args.init_logstd)),
        policy_network_kernel_init_fn=jax.nn.initializers.orthogonal,
        value_network_kernel_init_fn=jax.nn.initializers.orthogonal,
        mean_kernel_init_fn=jax.nn.initializers.orthogonal,
        mean_kernel_init_kwargs={"scale": 0.01},
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preset",
        choices=["10s", "5_5s"],
        default="5_5s",
    )

    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evals", type=int, default=5)

    cli = parser.parse_args()

    args = Args.create(preset=cli.preset)

    total_timesteps = (
        cli.steps if cli.steps is not None
        else args.total_timesteps
    )

    # Reuse the original Crazyflow environments.
    def make_env(num_envs):
        env = make_jitted_envs(
            num_envs=num_envs,
            coefs=reward_coefs(args),
            jax_device="gpu",
            dr_scale=0.0,
        )
        return CrazyflowBraxEnv(env)

    env = make_env(args.num_envs)
    eval_env = make_env(32)

    print("Devices:", jax.devices())
    print("Observation size:", env.observation_size)
    print("Action size:", env.action_size)
    print("Parallel environments:", args.num_envs)
    print("Training timesteps:", total_timesteps)

    network_factory = make_network_factory(args)


    start = time.perf_counter()

    def progress(num_steps, metrics):
        elapsed = time.perf_counter() - start

        reward = metrics.get(
            "eval/episode_reward", float("nan")
        )

        sps = metrics.get(
            "training/sps", float("nan")
        )

        episode_length = metrics.get(
            "eval/avg_episode_length", float("nan")
        )

        print(
            f"Steps: {int(num_steps):>10,} | "
            f"Reward: {reward:>8.2f} | "
            f"Episode length: {episode_length:>7.1f} | "
            f"SPS: {sps:>12,.0f} | "
            f"Elapsed: {elapsed:.2f}s",
            flush=True,
        )


    make_inference_fn, params, metrics = ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env=False,

        # Match the exact number of original PPO transitions.
        num_timesteps=(
            total_timesteps // args.batch_size
        ) * args.batch_size,

        num_envs=args.num_envs,
        num_eval_envs=32,
        num_evals=6,
        run_evals=True,

        episode_length=1000,
        action_repeat=1,

        unroll_length=args.num_steps,
        batch_size=args.num_envs // args.num_minibatches,
        num_minibatches=args.num_minibatches,
        num_updates_per_batch=args.update_epochs,

        learning_rate=args.actor_lr,
        discounting=args.gamma,
        gae_lambda=args.gae_lambda,

        clipping_epsilon=args.clip_coef,
        clipping_epsilon_value=args.clip_coef,

        entropy_cost=args.ent_coef,
        vf_loss_coefficient=args.vf_coef,

        normalize_observations=False,
        normalize_advantage=True,
        bootstrap_on_timeout=False,
        reward_scaling=1.0,
        max_grad_norm=None,

        deterministic_eval=True,
        network_factory=network_factory,
        progress_fn=progress,

        max_devices_per_host=1,
        seed=cli.seed,
    )


    elapsed = time.perf_counter() - start

    output = Path("saves/figure8")
    output.mkdir(parents=True, exist_ok=True)

    checkpoint = output / (
        f"brax_ppo_f8_{args.trajectory_time:g}s"
        f"_seed{cli.seed}.pkl"
    )

    model.save_params(str(checkpoint), params)

    print("\nTraining complete")
    print(f"Total wall time: {elapsed:.3f}s")
    print(f"Checkpoint: {checkpoint}")

    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
