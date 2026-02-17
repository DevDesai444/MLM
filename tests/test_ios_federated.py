from __future__ import annotations

import tempfile
import unittest

from vision_assistant.ios_federated import (
    IOSGlobalIntentState,
    aggregate_update,
    load_global_state,
    save_global_state,
)


class IOSFederatedTests(unittest.TestCase):
    def test_aggregate_update_weighted(self) -> None:
        state = IOSGlobalIntentState(
            intent_token_weights={"read_text": {"sign": 1.0}},
            total_examples=10,
        )
        local = {"read_text": {"sign": 3.0, "label": 2.0}}

        out = aggregate_update(state, local_weights=local, local_examples=30)
        self.assertEqual(out.total_examples, 40)
        self.assertAlmostEqual(out.intent_token_weights["read_text"]["sign"], 2.5)
        self.assertAlmostEqual(out.intent_token_weights["read_text"]["label"], 1.5)

    def test_load_and_save_global_state_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = f"{tmp_dir}/state.json"
            in_state = IOSGlobalIntentState(
                intent_token_weights={"general_chat": {"hello": 0.8}},
                total_examples=12,
            )
            save_global_state(path, in_state)
            out_state = load_global_state(path)
            self.assertEqual(out_state.total_examples, in_state.total_examples)
            self.assertEqual(out_state.intent_token_weights, in_state.intent_token_weights)


if __name__ == "__main__":
    unittest.main()
