
import jax
import jax.numpy as jnp

from brax.envs.base import Env, State


class CrazyflowBraxEnv(Env):
    """Expose a batched Crazyflow environment to Brax."""

    def __init__(self, env):
        self._env = env

    @property
    def observation_size(self):
        return self._env.single_observation_space.shape[0]

    @property
    def action_size(self):
        return self._env.single_action_space.shape[0]

    @property
    def backend(self):
        return "crazyflow"

    def reset(self, rng):
        # Brax supplies a batch of PRNG keys.
        # Crazyflow handles its own batched randomization.
        seed = jax.random.bits(rng[0], dtype=jnp.uint32)

        env, (obs, _) = self._env.reset(
            self._env, seed=seed
        )

        zeros = jnp.zeros(
            (env.num_envs,), dtype=jnp.float32
        )

        return State(
            pipeline_state=env,
            obs=obs,
            reward=zeros,
            done=zeros,
            metrics={"reward": zeros},
            info={
                "steps": zeros,
                "truncation": zeros,
                "episode_done": zeros,
                "episode_metrics": {
                    "sum_reward": zeros,
                    "length": zeros,
                },
            },
        )

    def step(self, state, action):
        env = state.pipeline_state

        env, (obs, reward, terminated, truncated, _) = (
            env.step(env, action)
        )

        reward = reward.astype(jnp.float32)
        done = (terminated | truncated).astype(jnp.float32)

        # Start new episode statistics after an autoreset.
        previous_done = state.done

        steps = (
            state.info["steps"] * (1.0 - previous_done) + 1.0
        )

        episode_reward = (
            state.info["episode_metrics"]["sum_reward"]
            * (1.0 - previous_done)
            + reward
        )

        info = {
            **state.info,
            "steps": steps,
            "truncation": jnp.zeros_like(done),
            "episode_done": done,
            "episode_metrics": {
                "sum_reward": episode_reward,
                "length": steps,
            },
        }

        return state.replace(
            pipeline_state=env,
            obs=obs,
            reward=reward,
            done=done,
            metrics={"reward": reward},
            info=info,
        )
