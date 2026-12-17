#!/bin/bash
# Runs in a fresh container that gets only the source directory from the agent.
set -uo pipefail
cd /testbed
python /tests/restore.py {source_dir} {test_dir} || exit 1
timeout {timeout} {test_cmd} --continue-on-collection-errors \
    --json-report --json-report-file=/tmp/report.json {test_dir} \
    > /logs/verifier/pytest.log 2>&1
python /tests/score.py /tmp/report.json /tests/test_ids.txt /logs/verifier/reward.json
