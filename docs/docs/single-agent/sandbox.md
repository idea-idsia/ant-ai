---
title: Sandbox
---

# Sandboxing tools

A [`Sandbox`][ant_ai.sandbox.sandbox.Sandbox] is an isolated environment, by default a Docker container, in which an agent's tools act. Use it to let an agent run commands and change files without giving it your machine.

## How it works

The agent loop, the hooks and the model calls stay in your process; only what the tools do happens in the container:

```mermaid
---
title: What runs where
---
flowchart LR
    LLM["LLM provider"]

    subgraph host["Your process"]
        Agent["Agent loop and hooks"]
    end

    subgraph container["Sandbox container (no network by default)"]
        Work["Commands and tools"]
        Files[("Files in /workspace")]
        Work <--> Files
    end

    Agent <-->|"model calls"| LLM
    Agent <-->|"tool calls and results"| Work
```

The agent therefore works even though the container has no network, and your API keys are not copied into it.

!!! warning "Containers are not virtual machines"
    The sandbox contains mistakes and most misuse, but containers share the host's kernel. For code you expect to be hostile, use a stronger runtime, such as gVisor with `DockerBackend(..., runtime="runsc")`. The agent's own code and hooks always run in your process.

## Placing an agent

Write the agent as you would without a sandbox. Then, with a Docker daemon running, open a sandbox from an image and place the agent in it:

```python
import asyncio

from ant_ai import Agent, Message, State, tool
from ant_ai.llm.integrations import LiteLLMChat
from ant_ai.sandbox import Sandbox
from ant_ai.tools.builtins import FilesystemTool, ShellTool


@tool
def count_lines(path: str) -> int:
    """Count the lines in a file."""
    with open(path) as file:
        return len(file.readlines())


coder = Agent(
    name="coder",
    system_prompt="Solve the task with your tools.",
    llm=LiteLLMChat("gpt-5-mini"),
    tools=[ShellTool(), FilesystemTool(), count_lines],
)


async def main():
    state = State(messages=[Message(role="user", content="Fix the bug in parser.py")])

    async with Sandbox("python:3.14") as sandbox:
        await sandbox.upload("my_repo", "/workspace")
        print(await sandbox.agent(coder).ainvoke(state))
        print((await sandbox.exec("git diff")).out)


if __name__ == "__main__":
    asyncio.run(main())
```

[`sandbox.agent()`][ant_ai.sandbox.sandbox.Sandbox.agent] returns an ordinary agent, so `stream`, hooks and observability work as usual. The original still acts on your machine. The container is removed when the sandbox closes, or when your program dies, so take out what you want to keep before then. A sandbox can be opened only once.

In synchronous code, use `with Sandbox(...)` and `sandbox.agent(coder).invoke(state)`.

Keep the part of a script that runs things under `if __name__ == "__main__":`, as above: the container imports the module of your tools.

### Where each tool runs

Every tool runs in the sandbox, those of nested agents included, or `agent()` raises an error. Only these stay in your process:

- [memory](memory.md), planning and questions to the user, which are part of the agent;
- the tools that you name in `host_tools`.

```python
sandboxed = sandbox.agent(coder, host_tools=["search_db"])
```

Use `host_tools` for a tool that needs a secret or a service that the sandbox must not reach. MCP and A2A tools, and those that act in an editor, can only run outside, so you must name them. The name of a nested agent keeps all of its tools outside. The model chooses the arguments, so check them as you would any untrusted input.

Tools that you give to the placed agent later, with `add_tool()`, run in the sandbox too, except MCP, A2A and editor tools. `agent()` logs where each tool runs:

```text
sandbox: tools of coder: in the sandbox: ShellTool_run, count_lines; on the host, not isolated: search_db
```

### Tools of your own

`ShellTool` and `FilesystemTool` work in any image with a POSIX shell. Your own Python tools also need a Python with your project's dependencies. It is installed in the container at their first call, for which you need [uv](https://docs.astral.sh/uv/) on your machine:

- **Time.** The first run ever builds a Linux copy of the dependencies, which can take minutes; later runs reuse it. To keep the wait out of a timed run, pass `Sandbox(..., runtime=True)` or await `sandbox.install()`.
- **Project.** The dependencies are those of the nearest `pyproject.toml` from your current directory up. Elsewhere, pass `project=`. List more packages in `requirements=`.
- **Packages.** Each dependency needs a prebuilt Linux wheel on its package index; git, local and source-only packages do not work.
- **Images.** x86-64 and ARM64 images with glibc 2.28 or later work; Alpine does not. The image does not need Python.
- **Programs.** Commands find the programs of the image. Those that your dependencies install, such as `ruff`, are found only by your own tools.

### What enters the sandbox

A tool is sent with what it uses, and nothing else of your project:

- the modules of yours that it imports, directly or not;
- the values that a function defined inside another one uses from around it;
- the fields of a tool class;
- the folders of the agent's [skills](skills.md), without files whose names look like secrets.

The log names the files and the values. **The agent can read all of it**, so do not keep a secret in a module that your tools import.

**Files that your tools read**, such as a template, and modules that they import by a computed name cannot be seen in the code. Name them, relative to the project. Likely secrets and, unless you name them directly, files that git ignores are left out:

```python
Sandbox("ubuntu:24.04", include=["templates", "my_project/plugins"])
```

**Variables** come from a mapping or a `.env` file. Every command of the agent can read them:

```python
Sandbox("ubuntu:24.04", env="sandbox.env")
```

**Something live cannot be sent**: a connection, a lock, an open file, a client or a model. `agent()` then raises an error that names it, such as ``query uses `db`, a live Connection``. Create it inside the tool, or in the module of the tool, or name the tool in `host_tools`:

```python
def make_tools(url: str):
    @tool
    def query(sql: str) -> list:
        """Query the database."""
        with connect(url) as db:  # not a connection from outside the function
            return db.execute(sql).fetchall()

    return [query]
```

A tool can call a model only if the sandbox has [network access](#network-access) and the key. Its calls are made from the container.

### State and context

- **State.** Your own tools share one process in the container for as long as the sandbox is open, so they keep what they hold in memory, also between calls of `agent()`. It is a copy: a list that a tool changes there does not change in your process.
- **Context.** A tool with a [`ctx` parameter](index.md#receiving-the-invocation-context-ctx) receives the [`InvocationContext`][ant_ai.core.types.InvocationContext], so its fields enter the container. They travel as JSON: a field that JSON does not keep, such as a `SecretStr`, ends the run. Declare such a field with `exclude=True` and a default to keep it in your process.

### Preparing the container

`setup` takes shell commands that run as root, in order, once the container starts, for instance to remove files that the agent must not see. A failed one raises a [`SandboxError`][ant_ai.sandbox.protocol.SandboxError]:

```python
Sandbox("my-task-image", setup=["rm -rf /workspace/solution"])
```

These commands have the sandbox's network access, which is none by default: to download something in them, [allow its hosts](#network-access).

### Interactive programs

`ShellTool` runs one command and returns its output when it ends; a program it leaves in the background does not hold the call. With `ShellTool(interactive=True)` the agent can also start programs that stay open, such as a Python interpreter, a debugger or a server, then type into them and read what they print, over several calls. This needs a Unix host.

## Serving agents

[`A2AServer`][ant_ai.a2a.server.app.A2AServer], [`ACPServer`][ant_ai.acp.server.server.ACPServer] and `Colony.agent()` take a function that creates the sandbox of a session. Each conversation then has its own, opened at its first message:

```python
from ant_ai.acp import ACPServer
from ant_ai.sandbox import Sandbox
from ant_ai.sandbox.integrations import DockerBackend

ACPServer(
    agent=coder,
    workflow=workflow,
    sandbox=lambda session: Sandbox(
        DockerBackend("ubuntu:24.04", mounts={session.cwd: "/workspace"})
    ),
).serve_stdio()
```

The function gets a [`SandboxSession`][ant_ai.sandbox.sessions.SandboxSession]: its `id`, the `user_id` of an authenticated caller, and over ACP the `cwd` open in the editor. Over A2A, set [`auth`](../multi-agent/index.md#authentication): without it, a caller who knows the context ID of a conversation also shares its sandbox.

A sandbox closes after 30 minutes without a message, and at most 20 are open at once. A conversation that goes on later, or whose container died, gets a new one **without its files**. To keep them, mount a directory named after `session.id`. To change the limits or name `host_tools`, pass a [`SessionSandboxes`][ant_ai.sandbox.sessions.SessionSandboxes]:

```python
A2AServer(
    agent=coder,
    workflow=workflow,
    agent_card=card,
    sandbox=SessionSandboxes(
        lambda session: Sandbox("ubuntu:24.04"),
        host_tools=["search_db"],
        idle_timeout=600,
        max_open=50,
    ),
)
```

The MCP servers and editor tools of an ACP session stay outside its sandbox. To serve both protocols from one process, give the same `SessionSandboxes` to both servers and pass `lifespan=sandboxes.lifespan` to the app that combines their routes.

## Commands and files

You can also use a sandbox directly:

```python
result = await sandbox.exec("python -m unittest", timeout=600)
print(result.returncode, result.timed_out, result.out, result.err)

await sandbox.exec(["python", "-"], stdin=b"print(1)", cwd="src")
await sandbox.exec("make", on_output=print)  # follow the output as it arrives

await sandbox.write_file("notes/todo.md", b"...")
data = await sandbox.read_file("notes/todo.md")
archive = await sandbox.pack(exclude=[".git"])  # the working directory, as a tar
```

A command that fails is a result, not an exception; `exec` raises only when it could not run the command. One that runs past its `timeout` is killed, and its result has `timed_out` set and the output up to then. Very long output keeps its start and end, and the result counts the bytes left out.

Redirect the output of a program you leave in the background, as in `server >log 2>&1 &`, or it may hold the call.

In synchronous code, use `with Sandbox(...)` and wrap each call in `sandbox.run(...)`, such as `sandbox.run(sandbox.exec("ls"))`. `run` also works from another thread, such as a sync tool, while the sandbox is open in async code.

### Copying files in and out

Relative paths start in the container's working directory, `/workspace` by default:

```python
async with Sandbox("ubuntu:24.04") as sandbox:
    await sandbox.upload("data", "/workspace/data")
    ...
    await sandbox.download("/workspace/report.md", "report.md")
```

Treat downloaded files as untrusted: they are what the agent left behind.

If the image already has files in the working directory, a warning says so, since the agent can see them. Pass another `workdir` to the `DockerBackend` to keep them out of sight.

### Mounting a directory

To work directly on a host directory, mount it with a [`DockerBackend`][ant_ai.sandbox.integrations.docker.DockerBackend]. The agent can then change or delete what it holds, unless you end the path with `:ro`, for read-only:

```python
from ant_ai.sandbox import Sandbox
from ant_ai.sandbox.integrations import DockerBackend

Sandbox(
    DockerBackend("ubuntu:24.04", mounts={"./repo": "/workspace", "./data": "/data:ro"})
)
```

## Container options

An image name stands for a `DockerBackend` with its defaults. Pass one yourself to change them. Besides `mounts`, `workdir` and `runtime`, the common ones are:

| Option | Meaning | Default |
| --- | --- | --- |
| `env` | Variables set in the container | None |
| `user` | User that commands run as | The image's |
| `cpus`, `memory` | Limits, such as `memory="8g"` | All that Docker has |
| `platform` | Platform of the image, such as `linux/amd64` | Docker's choice |
| `max_lifetime` | Seconds after which the container stops by itself | 12 hours |

## Network access

List the hosts that the container may reach. `*.example.com` stands for every subdomain:

```python
Sandbox("ubuntu:24.04", network=["pypi.org", "files.pythonhosted.org"])
```

The container then has no route out except a proxy, which runs in a second container and lets through HTTP and HTTPS to the public addresses of these hosts. It needs Docker Engine 28 or later. Programs find the proxy through `HTTP_PROXY` and `HTTPS_PROXY`; one that ignores these variables has no network.

`network=True` gives full network access.

!!! warning "An allowed host can receive data"
    The proxy does not look inside HTTPS. An agent can send data to any host you allow, so list only those you trust with what is in the sandbox.

## Snapshots

A snapshot saves the files of a sandbox as a Docker image, from which you can start others. Use it to try several continuations from one state, or to prepare an environment once:

```python
async with Sandbox("ubuntu:24.04") as sandbox:
    await sandbox.upload("my_repo", "/workspace")
    image = await sandbox.snapshot()

async with Sandbox(image) as first, Sandbox(image) as second:
    ...
```

It does not hold running programs, what tools keep in memory, or mounted directories. Pass the options of the `DockerBackend`, `env` included, again. Anything the agent wrote to a file is saved, so treat the image as untrusted too.

Snapshots stay until you remove them. This removes all that no container uses:

```sh
docker image prune --all --filter label=ant-ai.sandbox=snapshot
```

## Failures and cancellation

- **A tool fails.** The exception goes to the model, as [without a sandbox](index.md#reporting-failures).
- **The process of your tools dies**, for instance because one uses too much memory. The calls it was running fail, and the model is told that the tools lost what they kept in memory. The next call starts a new process; files are still there.
- **The sandbox stops working**, for instance because its container is gone. The run ends with a [`SandboxUnavailableError`][ant_ai.sandbox.protocol.SandboxUnavailableError]. A [server](#serving-agents) opens a new one at the next message.
- **Your program dies.** The container removes itself.
- **The run is cancelled.** The commands of `ShellTool` are stopped. Your own sync tools run to their end, unless they check `ant_ai.tools.is_cancelled()`.

## Benchmarks

To run whole benchmarks with their scoring, use the [Harbor](https://github.com/harbor-framework/harbor) integration, which needs the `harbor` extra:

```sh
uv add "ant-ai[harbor]"
harbor run -p <task directory> \
    -a ant_ai.sandbox.integrations.harbor:AntAgent \
    --ak agent=my_project.agents:agent --ak max_tokens=500000
```

Harbor starts each task's container and sets its network policy. With `--model`, that model answers the agent's calls instead of its own.

For more than one agent, pass `--ak run=my_project.runs:solve` instead of `agent`, the import path of a function that gets the task and the open sandbox:

```python
# my_project/runs.py
from ant_ai import Agent, Message, State
from ant_ai.llm.integrations import LiteLLMChat
from ant_ai.sandbox import Sandbox
from ant_ai.sandbox.integrations.harbor import metered
from ant_ai.tools.builtins import ShellTool


async def solve(instruction: str, sandbox: Sandbox) -> None:
    coder = Agent(
        name="coder",
        system_prompt="Solve the task with your tools.",
        llm=LiteLLMChat("gpt-5-mini"),
        tools=[ShellTool()],
    )
    state = State(messages=[Message(role="user", content=instruction)])
    await metered(sandbox.agent(coder)).ainvoke(state)
```

[`metered`][ant_ai.sandbox.integrations.harbor.metered] makes an agent's model calls, and those of its nested agents, count towards the budgets of the run and follow `--model`; the usage is reported by agent. Model calls that your own tools make in the container are not counted.

The repository's `examples/benchmarks` folder has an example agent and a generator of [commit0](https://github.com/commit-0/commit0) tasks.

## Writing your own backend

`ShellTool` and `FilesystemTool` take any [`Environment`][ant_ai.environment.protocol.Environment]: something that runs commands and reads and writes files. [`LocalEnvironment`][ant_ai.environment.local.LocalEnvironment] is your machine, and the default: the current directory, or the one in `ANT_AI_WORKSPACE`.

To run tools somewhere other than Docker, implement [`SandboxBackend`][ant_ai.sandbox.protocol.SandboxBackend], which adds starting, closing and copying files, and pass it to `Sandbox` in place of the image. Subclass [`ShellEnvironment`][ant_ai.environment.shell.ShellEnvironment] to get the file methods from POSIX commands, so a backend that can run a command needs little more.

## Cleaning up

Containers are removed when the sandbox closes. Cached dependencies that were not used for 14 days are removed automatically. To remove every unused one now:

```python
import asyncio
from datetime import timedelta

from ant_ai.sandbox import clean_runtimes

asyncio.run(clean_runtimes(max_age=timedelta(0)))
```
