
import os

os.environ["SCIPY_ARRAY_API"] = "1"

import crazyflow
import jax
import numpy as np

from brax.io import model
from brax.training.agents.ppo import networks
from crazyflow.dynamics import Dynamics, load_params

from crazyflow_experiments.figure8 import MODEL_DIR
from crazyflow_experiments.figure8.controller import AttitudeRL
from crazyflow_experiments.figure8.train_ppo import Args
from crazyflow_experiments.figure8.train_brax_ppo import (
    make_network_factory,
)


class BraxAttitudeRL(AttitudeRL):

    def __init__(
        self,
        initial_obs,
        trajectory,
        algorithm,
        drone_model,
        ctrl_freq,
        trajectory_time,
        dr_scale=0.0,
    ):
        self.freq = ctrl_freq
        self.algo_name = "brax_ppo_f8"

        drone_params = load_params(
            Dynamics.first_principles, drone_model
        )

        self.drone_mass = drone_params["mass"]
        self.thrust_min = drone_params["thrust_min"] * 4
        self.thrust_max = drone_params["thrust_max"] * 4

        preset = f"{trajectory_time:g}s".replace(".", "_")
        args = Args.create(preset=preset)

        checkpoint = MODEL_DIR / (
            f"brax_ppo_f8_{trajectory_time:g}s_seed42.pkl"
        )

        print(f"Loading Brax policy: {checkpoint}")

        params = model.load_params(str(checkpoint))

        # Reconstruct the exact training network.
        ppo_network = make_network_factory(args)(
            observation_size=17 + 3 * args.n_samples,
            action_size=4,
        )

        make_policy = networks.make_inference_fn(ppo_network)

        self.policy = jax.jit(
            make_policy(params, deterministic=True)
        )

        self.key = jax.random.PRNGKey(0)

        self.last_action = np.zeros(4, dtype=np.float32)

        self._N = args.n_samples
        self._dt = args.samples_dt

        self.trajectory = trajectory
        self._t_start = initial_obs["t"]
        self._t_end = trajectory.duration

        # Compile inference.
        action, _ = self.policy(
            self._obs_rl(initial_obs)[None],
            self.key,
        )
        action.block_until_ready()

    def __call__(self, obs):

        policy_obs = self._obs_rl(obs)[None]

        action, _ = self.policy(policy_obs, self.key)

        action = np.asarray(action)[0].copy()

        # Preserve the original controller behavior.
        action[2] = 0.0

        self.last_action = action.copy()

        return self._scale_actions(action).astype(np.float32)
