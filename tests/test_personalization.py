from __future__ import annotations

import unittest

import numpy as np

from vision_assistant.federated import fedavg
from vision_assistant.personalization import HashingTextFeaturizer, InteractionExample, PersonalizationHead


class PersonalizationTests(unittest.TestCase):
    def test_hashing_featurizer_is_deterministic(self) -> None:
        feat = HashingTextFeaturizer(dim=64)
        a = feat.transform("Read the sign")
        b = feat.transform("Read the sign")
        self.assertTrue(np.allclose(a, b))

    def test_training_improves_accuracy_on_tiny_dataset(self) -> None:
        intents = ("read_text", "describe_scene")
        model = PersonalizationHead(intents=intents, feature_dim=128, learning_rate=0.2)
        data = [
            InteractionExample(command="Read that label", intent="read_text"),
            InteractionExample(command="Tell me what text says", intent="read_text"),
            InteractionExample(command="Describe what you see", intent="describe_scene"),
            InteractionExample(command="What is happening in front of me", intent="describe_scene"),
        ]
        before = model.evaluate(data)
        model.train(data, epochs=25)
        after = model.evaluate(data)
        self.assertGreater(after, before)
        self.assertGreaterEqual(after, 0.75)

    def test_fedavg_weighted_mean(self) -> None:
        params_a = [np.array([[1.0, 1.0]], dtype=np.float32), np.array([0.0], dtype=np.float32)]
        params_b = [np.array([[3.0, 3.0]], dtype=np.float32), np.array([2.0], dtype=np.float32)]
        out = fedavg([(params_a, 1), (params_b, 3)])
        self.assertTrue(np.allclose(out[0], np.array([[2.5, 2.5]], dtype=np.float32)))
        self.assertTrue(np.allclose(out[1], np.array([1.5], dtype=np.float32)))


if __name__ == "__main__":
    unittest.main()
