"""Write the share of the benchmark's own tests that passed."""

import json
import sys
from pathlib import Path

report, test_ids, reward = map(Path, sys.argv[1:])
expected = [line for line in test_ids.read_text().splitlines() if line]
tests = json.loads(report.read_text())["tests"] if report.exists() else []
passed = {t["nodeid"] for t in tests if t.get("call", {}).get("outcome") == "passed"}
score = sum(test_id in passed for test_id in expected) / len(expected)
reward.write_text(json.dumps({"reward": score, "resolved": float(score == 1)}))
