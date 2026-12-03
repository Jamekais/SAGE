"""Verify legacy weights and SAGE weights load strictly into the complete model."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from evaluate import load_agent
from agents import SAGEAgent
from agents.SAGE import Actor, ObsEncoder


LEGACY_NAMES = {'SAT': 'state_auxiliary_task', 'OAT': 'obs_auxiliary_task'}


class ExportedWeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.project = Path(__file__).resolve().parents[1]


    def test_all_exported_networks_load_into_sage(self):
        paths = sorted((self.project / 'weights').glob('*/*.pt'))
        self.assertTrue(paths, 'No exported weights found')
        for path in paths:
            with self.subTest(weights=str(path.relative_to(self.project))):
                weights = torch.load(path, map_location='cpu', weights_only=True)
                agent = load_agent(path)
                self.assertIs(type(agent), SAGEAgent)
                self.assertEqual(len(weights), 13)
                self.assertEqual(sum(map(len, weights.values())), 167)
                for name, expected in weights.items():
                    actual = getattr(agent, LEGACY_NAMES.get(name, name)).state_dict()
                    self.assertEqual(actual.keys(), expected.keys())
                    for key, tensor in expected.items():
                        self.assertEqual(actual[key].dtype, tensor.dtype)
                        self.assertTrue(torch.equal(actual[key], tensor), (str(path), name, key))

                self.assertIs(type(agent.obs_encoder), ObsEncoder)
                self.assertIs(type(agent.obs_actor), Actor)
                self.assertFalse(agent.training)
                observation = np.arange(np.prod(agent.observation_shape), dtype=np.int64)
                observation = observation.reshape(agent.observation_shape)
                observation = (observation % 256).astype(np.uint8)
                action = agent.act(observation, state=None, step=0, eval_mode=True)
                self.assertEqual(action.shape, agent.action_shape)
                self.assertTrue(np.isfinite(action).all())
                self.assertTrue(np.all(np.abs(action) <= 1.0))
                for name in weights:
                    module = getattr(agent, LEGACY_NAMES.get(name, name))
                    self.assertFalse(module.training)
                    self.assertTrue(all(not parameter.requires_grad
                                        for parameter in module.parameters()))
                del agent, weights


class WeightCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.agent = SAGEAgent(
            obs_shape=(3, 20, 20), state_shape=(6,), action_shape=(2,), device='cpu',
            actor_lr=0.0, critic_lr=0.0, encoder_lr=0.0,
            feature_dim=4, hidden_dim=8, latent_a_dim=3,
            critic_target_tau=0.0, num_expl_steps=0, update_every_steps=1,
            stddev_schedule='0.1', beta_schedule='0.0', alpha_schedule='0.0',
            stddev_clip=0.0, discount=1.0, batch_size=1, multi_step=1, nce=True,
        )
        cls.weights = {name: module.state_dict() for name, module in vars(cls.agent).items()
                       if isinstance(module, torch.nn.Module) and module.state_dict()}

    def test_old_and_new_weight_names_produce_identical_actions_and_shared_encoders(self):
        reverse_names = {new: old for old, new in LEGACY_NAMES.items()}
        observation = (np.arange(3 * 20 * 20).reshape(3, 20, 20) % 256).astype(np.uint8)
        expected = self.agent.act(observation, None, 0, eval_mode=True)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pt'
            for names in ({}, reverse_names):
                with self.subTest(names=names):
                    torch.save({names.get(name, name): state
                                for name, state in self.weights.items()}, path)
                    agent = load_agent(path, image_size=20)
                    self.assertIs(type(agent), SAGEAgent)
                    np.testing.assert_array_equal(
                        agent.act(observation, None, 0, eval_mode=True), expected)
                    self.assertIs(agent.state_auxiliary_task.state_encoder, agent.state_encoder)
                    self.assertIs(agent.state_auxiliary_task.state_act_encoder,
                                  agent.state_action_encoder)
                    self.assertIs(agent.obs_auxiliary_task.obs_encoder, agent.obs_encoder)
                    self.assertIs(agent.obs_auxiliary_task.obs_act_encoder,
                                  agent.obs_action_encoder)

    def test_missing_unexpected_and_duplicate_networks_are_rejected(self):
        missing = {name: state for name, state in self.weights.items()
                   if name != 'state_auxiliary_task'}
        unexpected = dict(self.weights, extra_network={})
        duplicate = dict(self.weights, SAT=self.weights['state_auxiliary_task'])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pt'
            for weights, message in ((missing, 'missing=.*state_auxiliary_task'),
                                     (unexpected, 'unexpected=.*extra_network'),
                                     (duplicate, 'Duplicate exported network')):
                with self.subTest(message=message):
                    torch.save(weights, path)
                    with self.assertRaisesRegex(ValueError, message):
                        load_agent(path, image_size=20)

    def test_tensor_keys_and_shapes_are_loaded_strictly(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pt'
            for error in ('missing', 'unexpected', 'shape'):
                with self.subTest(error=error):
                    state = dict(self.weights['obs_critic'])
                    if error == 'missing':
                        state.pop('Q1.0.bias')
                    elif error == 'unexpected':
                        state['extra_tensor'] = torch.zeros(1)
                    else:
                        state['Q1.0.weight'] = state['Q1.0.weight'][:1]
                    torch.save(dict(self.weights, obs_critic=state), path)
                    with self.assertRaises(RuntimeError):
                        load_agent(path, image_size=20)


if __name__ == '__main__':
    unittest.main()
