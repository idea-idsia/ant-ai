# Benchmarks

Run an ant-ai agent on any [Harbor](https://github.com/harbor-framework/harbor)
dataset. Harbor starts each task's container and scores the result; the agent
runs on your machine and its tools in the container, so tasks without network
work and no API key enters the container.

```sh
uv sync --extra harbor
export OPENAI_API_KEY=...

uv run harbor run -p <task or dataset directory> \
    -a ant_ai.sandbox.integrations.harbor:AntAgent \
    --ak agent=examples.benchmarks.agent:agent \
    --ak max_steps=50 --ak max_tokens=500000
```

`agent.py` is the agent: replace it with the import path of your own. Other
`--ak` options are listed by
`uv run harbor agent schema ant_ai.sandbox.integrations.harbor:AntAgent`.
`--model <LiteLLM model>` answers the agent's calls with another model, and
`--ae NAME=value` sets a variable inside. The events of a run are in
`agent/events.jsonl` of its trial directory.

## commit0

Harbor has no commit0 tasks, so `commit0/generate.py` makes them:

```sh
uv run python examples/benchmarks/commit0/generate.py tasks/commit0 --repo minitorch
uv run harbor run -p tasks/commit0/minitorch -a oracle   # checks the task itself
```

- The published images hold the reference solution in their git history. The task
  image replaces that history with a single commit of the starting code.
- The agent has no network.
- The tests run in a fresh container that gets only the library's source from the
  agent, with the benchmark's own tests put back. The reward is the share of
  commit0's list of tests that pass.
- The submitted code still runs in the same process as the tests, as in commit0
  itself, so code written to deceive pytest is not detected.

The images are built for x86-64 and are slow on other machines.
