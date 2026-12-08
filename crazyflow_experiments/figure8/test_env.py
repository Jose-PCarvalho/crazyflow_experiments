
import time

import jax
import jax.numpy as jnp

from crazyflow_experiments.figure8.train_ppo import (
    Args,
    make_jitted_envs,
    reward_coefs,
)

NUM_ENVS = 1024
NUM_STEPS = 1000

args = Args.create(preset="5_5s")

env = make_jitted_envs(
    num_envs=NUM_ENVS,
    coefs=reward_coefs(args),
    jax_device="gpu",
    dr_scale=0.0,
)

env, (obs, info) = env.reset(env, seed=42)

action_dim = env.single_action_space.shape[0]
actions = jnp.zeros((NUM_ENVS, action_dim))

print("Devices:", jax.devices())
print("Observation shape:", obs.shape)
print("Action shape:", actions.shape)

env, (obs, reward, terminated, truncated, info) = (
    env.step(env, actions)
)

print("Reward shape:", reward.shape)
print("Terminated shape:", terminated.shape)
print("Truncated shape:", truncated.shape)
print("Info keys:", list(info.keys()))


@jax.jit
def rollout(env, actions):

    def body(env, _):
        env, (obs, reward, terminated, truncated, info) = (
            env.step(env, actions)
        )
        return env, reward.mean()

    return jax.lax.scan(
        body, env, None, length=NUM_STEPS
    )


# Compile and warm up
start = time.perf_counter()
_, rewards = rollout(env, actions)
rewards.block_until_ready()

print("First run:", time.perf_counter() - start, "s")

# Benchmark
start = time.perf_counter()
_, rewards = rollout(env, actions)
rewards.block_until_ready()

elapsed = time.perf_counter() - start

print(f"Rollout time: {elapsed:.4f} s")
print(f"Throughput: {NUM_ENVS * NUM_STEPS / elapsed:,.0f} steps/s")

env.close()
