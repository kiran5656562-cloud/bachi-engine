#!/usr/bin/env python3
import json
import subprocess
import sys

result = subprocess.run(
    [sys.executable, "tools/plan_rnn_size.py", "--target-mb", "100", "--vocab", "8192"],
    check=True, capture_output=True, text=True,
)
plan = json.loads(result.stdout)
assert plan["status"] == "size_plan_only_not_trained"
assert plan["checkpoint_weight_bytes"] <= 100_000_000
assert 100_000_000 - plan["checkpoint_weight_bytes"] < 100_000
assert plan["trainable_parameters"] > 24_000_000
assert plan["format"] == "float32"
print("100 MB RNN size-plan test passed.")
