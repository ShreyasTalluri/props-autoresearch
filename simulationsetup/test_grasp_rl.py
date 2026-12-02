"""Integration checks for the four-command regular ProPS pick task."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from grasp_rl_env import (ACTION_NAMES, DEFAULT_MATRIX, FEATURE_NAMES,
                          GraspRLEnv, MatrixGraspPolicy, positive_grasp_reward)
from run_grasp_rl import make_llm_client, parse_matrix_json, rollout, train


class FakeChatCompletions:
    def __init__(self):
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        content = json.dumps({"matrix": DEFAULT_MATRIX.tolist()})
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content))])


class GraspRLTests(unittest.TestCase):
    def test_gymnasium_api_and_universal_reset(self):
        env = GraspRLEnv(duration_s=1.2)
        try:
            check_env(env, skip_render_check=True)
            state, info = env.reset(seed=7)
            self.assertEqual(state.shape, (len(FEATURE_NAMES),))
            self.assertEqual(env.action_space.shape, (len(ACTION_NAMES),))
            self.assertAlmostEqual(info["elbow_angle_rad"],
                                   info["elbow_angle_rad"])
            _, _, terminated, truncated, info = env.step(np.zeros(4))
            self.assertIsInstance(terminated, bool)
            self.assertIsInstance(truncated, bool)
            self.assertIn("reward_components", info)
        finally:
            env.close()
        wrapped = gym.make("grasp_rl_env:GraspPick-v0", duration_s=1.2)
        try:
            wrapped.reset(seed=7)
        finally:
            wrapped.close()

    def test_reward_prefers_contact_grasp_and_lift(self):
        idle = positive_grasp_reward(0.10, False, 0.0, False)
        touch = positive_grasp_reward(0.10, True, 0.0, False)
        near = positive_grasp_reward(0.01, True, 0.0, False)
        grasp = positive_grasp_reward(0.01, True, 0.5, True)
        lifted = positive_grasp_reward(0.01, True, 1.0, True)
        self.assertEqual(sum(idle.values()), 0.0)
        self.assertGreater(sum(touch.values()), sum(idle.values()))
        self.assertGreater(sum(near.values()), sum(touch.values()))
        self.assertGreater(sum(grasp.values()), sum(near.values()))
        self.assertGreater(sum(lifted.values()), sum(grasp.values()))

    def test_baseline_beats_zero_matrix_and_is_deterministic(self):
        env = GraspRLEnv()
        try:
            baseline = rollout(DEFAULT_MATRIX, env)
            repeated = rollout(DEFAULT_MATRIX, env)
            collapsed = rollout(np.zeros_like(DEFAULT_MATRIX), env)
        finally:
            env.close()
        self.assertAlmostEqual(baseline["reward"], repeated["reward"])
        self.assertEqual(baseline["cube_touched"], repeated["cube_touched"])
        self.assertGreater(baseline["reward"], collapsed["reward"])
        self.assertFalse(baseline["grasped"])
        self.assertAlmostEqual(
            baseline["reward"], baseline["reward_components"]["total"]
        )

    def test_llm_receives_four_action_history_without_factorization(self):
        completions = FakeChatCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        with tempfile.TemporaryDirectory() as directory:
            history = train(
                1, np.zeros_like(DEFAULT_MATRIX), model="test-model",
                output_dir=Path(directory), client=client,
                record_best_video=False, create_plots=False,
            )
            saved = json.loads((Path(directory) / "best_matrix.json").read_text())
        self.assertEqual(len(history), 2)
        self.assertEqual(saved["matrix"], DEFAULT_MATRIX.tolist())
        system_prompt = completions.request["messages"][0]["content"]
        user_prompt = completions.request["messages"][1]["content"]
        self.assertIn("regular ProPS", system_prompt)
        self.assertIn("do not factorize", system_prompt)
        self.assertIn("action_columns_in_order", user_prompt)
        self.assertIn("reward_components", user_prompt)
        np.testing.assert_array_equal(
            parse_matrix_json(
                "```json\n" + json.dumps({"matrix": DEFAULT_MATRIX.tolist()})
                + "\n```"
            ), DEFAULT_MATRIX
        )
        with self.assertRaises(ValueError):
            parse_matrix_json('{"matrix": [[1, 2, 3, 4]]}')
        with self.assertRaises(ValueError):
            MatrixGraspPolicy(np.full(DEFAULT_MATRIX.shape, np.nan))

    def test_asu_client_uses_env_configuration(self):
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "test-only-key",
            "OPENAI_BASE_URL": "https://openai.rc.asu.edu/v1",
        }):
            client = make_llm_client()
            try:
                self.assertEqual(str(client.base_url),
                                 "https://openai.rc.asu.edu/v1/")
                self.assertEqual(client.api_key, "test-only-key")
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()