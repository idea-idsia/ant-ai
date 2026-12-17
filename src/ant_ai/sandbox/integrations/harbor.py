from __future__ import annotations

import asyncio
import errno
import posixpath
import re
import shlex
import tempfile
import uuid
from contextlib import aclosing
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import litellm
from harbor.agents.base import BaseAgent as HarborAgent
from harbor.agents.options import AgentOptions
from harbor.models.agent.context import ModelUsage
from harbor.models.task.config import NetworkMode
from pydantic import Field, field_validator, model_validator

from ant_ai.core._sync import finish
from ant_ai.core.events import MaxStepsReachedEvent
from ant_ai.core.message import Message
from ant_ai.core.types import State
from ant_ai.environment.protocol import DEFAULT_MAX_OUTPUT, Command, ExecResult
from ant_ai.environment.shell import _PACK, _UNPACK, ShellEnvironment
from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from ant_ai.sandbox.imports import import_function
from ant_ai.sandbox.integrations._metering import (
    BudgetExceededError,
    Meter,
    metered as metered_agent,
)
from ant_ai.sandbox.protocol import Network, SandboxError, SandboxUnavailableError
from ant_ai.sandbox.sandbox import Sandbox

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

    from ant_ai.agent.base import BaseAgent
    from ant_ai.llm.protocol import ChatLLM


class HarborBackend(ShellEnvironment):
    """A `SandboxBackend` over an environment that Harbor has started.

    Harbor owns the environment and its network policy: `start` checks them and
    `close` leaves the environment running. Harbor returns output as text, so
    `exec` does too, encoded as UTF-8; what is in files moves through Harbor's own
    copies.
    """

    def __init__(self, environment: BaseEnvironment) -> None:
        self._environment: BaseEnvironment = environment
        self._workdir: str | None = None

    @property
    def workdir(self) -> str:
        if self._workdir is None:
            raise SandboxError("The Harbor backend is not started")
        return self._workdir

    async def start(self, *, network: Network) -> None:
        policy = self._environment.network_policy
        mode: NetworkMode = policy.network_mode
        if not isinstance(network, bool):
            listed = mode == NetworkMode.ALLOWLIST and {*policy.allowed_hosts} <= {
                *network
            }
            if not listed and mode != NetworkMode.NO_NETWORK:
                raise SandboxError(
                    "The Harbor environment can reach other hosts than those in "
                    "`network`: set its allowlist in the task"
                )
        elif not network and mode != NetworkMode.NO_NETWORK:
            raise SandboxError(
                f"The Harbor environment's network mode is '{mode.value}', not "
                f"'{NetworkMode.NO_NETWORK.value}': set it in the task"
            )
        result = await self._environment.exec("pwd")
        workdir: str = (result.stdout or "").strip()
        if result.return_code != 0 or not workdir.startswith("/"):
            raise SandboxError(
                f"Cannot run commands in the Harbor environment: {result.stdout}"
            )
        self._workdir = workdir

    async def exec(
        self,
        command: Command,
        *,
        stdin: bytes | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        user: str | None = None,
        timeout: float | None = None,
        max_output: int | None = None,
        on_output: Callable[[str], None] | None = None,
    ) -> ExecResult:
        # Harbor merges the two outputs and kills only its own client: the
        # command writes to files, and its process group is written down.
        run_dir = f"/tmp/.ant-ai-{uuid.uuid4().hex}"
        shell: str = command if isinstance(command, str) else shlex.join(command)
        given = "/dev/null"
        if stdin is not None:
            given = f"{run_dir}.in"
            await self._upload_bytes(stdin, given)
        directory: str = posixpath.join(self.workdir, cwd or ".")
        tracked = (
            f"mkdir -p {run_dir} && cd {shlex.quote(directory)} || exit 1; "
            "{ read -r _ _ _ _ group _ < /proc/$$/stat; } 2> /dev/null; "
            f"echo $group > {run_dir}/pid; "
            f"sh -c {shlex.quote(shell)} <{given} >{run_dir}/out 2>{run_dir}/err; "
            f"echo $? > {run_dir}/rc"
        )
        timed_out = False
        try:
            async with asyncio.timeout(timeout):
                await self._environment.exec(
                    tracked, env=dict(env or {}) or None, user=user
                )
        except TimeoutError:
            timed_out = True
            await finish(self._kill(run_dir, user))
        except asyncio.CancelledError:
            await finish(self._kill(run_dir, user))
            raise
        limit: int = DEFAULT_MAX_OUTPUT if max_output is None else max_output
        result = await self._collect(run_dir, limit, timed_out, user)
        if stdin is not None:
            # The copy belongs to root.
            await self._environment.exec(f"rm -f {given}", user="root")
        if on_output and (output := result.out + result.err):
            on_output(output)
        return result

    async def _collect(
        self, run_dir: str, limit: int, timed_out: bool, user: str | None
    ) -> ExecResult:
        """The result written to `run_dir`, which it then removes.

        As the user of the command, which could have put links to other files there.
        """
        mark: str = uuid.uuid4().hex
        half, rest = limit // 2, limit - limit // 2
        emit = (
            f'emit() {{ if [ "$(wc -c <"$1")" -le {limit} ]; then cat "$1"; '
            f'else head -c {half} "$1"; tail -c {rest} "$1"; fi; }}; '
        )
        read = await self._environment.exec(
            f"cd {run_dir} 2>/dev/null || exit 1; {emit}"
            'echo "$(cat rc 2>/dev/null) $(wc -c <out) $(wc -c <err)"; '
            f"emit out; printf '\\n{mark}\\n'; emit err; rm -rf {run_dir}",
            user=user,
        )
        head, _, body = (read.stdout or "").partition("\n")
        fields = head.split()
        if read.return_code != 0 or len(fields) not in (2, 3):
            if await self.alive():
                raise SandboxError(f"Could not run a command: {read.stdout}")
            raise SandboxUnavailableError(
                f"The Harbor environment is gone: {read.stdout}"
            )
        stdout, _, stderr = body.partition(f"\n{mark}\n")
        sizes = [int(size) for size in fields[-2:]]
        out, err = stdout.encode(), stderr.encode()
        returncode = None if timed_out or len(fields) == 2 else int(fields[0])
        return ExecResult(
            stdout=out,
            stderr=err,
            returncode=returncode,
            timed_out=timed_out,
            stdout_omitted=max(sizes[0] - len(out), 0),
            stderr_omitted=max(sizes[1] - len(err), 0),
        )

    async def _kill(self, run_dir: str, user: str | None) -> None:
        """Kill the process group written in `run_dir`."""
        await self._environment.exec(
            f'group=$(cat {run_dir}/pid) && [ "$group" -gt 1 ] && kill -9 -- "-$group"',
            user=user,
        )

    async def alive(self) -> bool:
        try:
            return (await self._environment.exec("true")).return_code == 0
        except Exception:
            return False

    async def read_file(self, path: str) -> bytes:
        source = posixpath.join(self.workdir, path)
        # Harbor copies as root: check first that the agent may read it.
        quoted: str = shlex.quote(source)
        found = await self._environment.exec(
            f"test -f {quoted} || exit 2; test -r {quoted}"
        )
        if found.return_code == 2:
            raise FileNotFoundError(errno.ENOENT, "No such file", path)
        if found.return_code != 0:
            raise PermissionError(errno.EACCES, "Permission denied", path)
        with tempfile.TemporaryDirectory(prefix="ant-ai-") as host:
            target = Path(host, "file")
            await self._environment.download_file(source, target)
            return target.read_bytes()

    async def _upload_bytes(self, data: bytes, target: str) -> None:
        with tempfile.TemporaryDirectory(prefix="ant-ai-") as host:
            source = Path(host, "file")
            source.write_bytes(data)
            # The copy keeps it, and the agent's user must be able to read it.
            source.chmod(0o644)
            await self._environment.upload_file(source, target)

    async def pack(
        self,
        path: str = ".",
        *,
        exclude: Sequence[str] = (),
        exclude_caches: bool = True,
    ) -> bytes:
        archive = f"/tmp/.ant-ai-{uuid.uuid4().hex}.tar"
        command = ["sh", "-c", f"(\n{_PACK}\n) >{archive}", "sh", path, *exclude]
        env = {"ANT_AI_EXCLUDE_CACHES": "1"} if exclude_caches else None
        packed = await self.exec(command, env=env)
        try:
            if not packed.ok:
                raise OSError(packed.err.strip() or f"Cannot pack {path}")
            return await self.read_file(archive)
        finally:
            await self._environment.exec(f"rm -f {archive}", user="root")

    async def unpack(self, path: str, data: bytes) -> None:
        archive = f"/tmp/.ant-ai-{uuid.uuid4().hex}.tar"
        await self._upload_bytes(data, archive)
        unpacked = await self.exec(
            [
                "sh",
                "-c",
                f"{_UNPACK} <{archive}; status=$?; rm -f {archive}; exit $status",
                "sh",
                path,
            ]
        )
        if not unpacked.ok:
            raise OSError(unpacked.err.strip() or f"Cannot unpack into {path}")

    async def upload(self, source: Path, target: str) -> None:
        source, target = source.resolve(), posixpath.join(self.workdir, target)
        if source.is_dir():
            await self._environment.exec(f"mkdir -p {shlex.quote(target)}", user="root")
            await self._environment.upload_dir(source, target)
        else:
            await self._environment.upload_file(source, target)

    async def download(self, source: str, target: Path) -> None:
        source = posixpath.join(self.workdir, source)
        if await self._environment.is_dir(source, user="root"):
            target.mkdir(parents=True, exist_ok=True)
            await self._environment.download_dir(source, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            await self._environment.download_file(source, target)

    async def close(self) -> None:
        """Do nothing: Harbor stops the environment."""


def report(meter: Meter, context: AgentContext) -> None:
    """Fill in the token counts of `context`, and the cost if every price is known."""
    models = {
        model: ModelUsage(
            n_input_tokens=usage.input_tokens,
            n_output_tokens=usage.output_tokens,
            n_cache_tokens=usage.cache_tokens,
        )
        for model, usage in meter.usage.items()
    }
    for model, usage in models.items():
        usage.cost_usd = _cost(model, usage)
    costs = [u.cost_usd for u in models.values() if u.cost_usd is not None]
    context.n_input_tokens = sum(u.n_input_tokens for u in models.values())
    context.n_output_tokens = sum(u.n_output_tokens for u in models.values())
    context.n_cache_tokens = sum(u.n_cache_tokens for u in models.values())
    context.cost_usd = sum(costs) if len(costs) == len(models) else None
    context.model_usage = models


def _cost(model: str, usage: ModelUsage) -> float | None:
    try:
        prompt, completion = litellm.cost_per_token(
            model=model,
            prompt_tokens=usage.n_input_tokens,
            completion_tokens=usage.n_output_tokens,
            cache_read_input_tokens=usage.n_cache_tokens,
        )
    except Exception:  # litellm raises a bare one for a model it has no price of
        return None
    return prompt + completion


# Between requirements: not in the extras `[a,b]` nor before a version like `<3`.
_NEXT_REQUIREMENT = re.compile(r",(?![^\[\]]*\])(?!\s*[<>=!~])")


def _parts(values: list[str]) -> list[str]:
    return [value.strip() for value in values if value.strip()]


class AntAgentOptions(AgentOptions):
    """The `--agent-kwarg` options of `AntAgent`; give `agent` or `run`."""

    agent: str | None = Field(
        default=None, description="Import path of the agent, `module:attribute`."
    )
    run: str | None = Field(
        default=None,
        description="Import path of `async def run(instruction: str, sandbox: "
        "Sandbox) -> str`, which runs any agents it likes on the task.",
    )
    project: str | None = Field(
        default=None, description="Directory of the agent's code; found by default."
    )
    requirements: list[str] | None = Field(
        default=None,
        description="Packages the agent needs, separated by commas or as a JSON "
        "list; found by default.",
    )
    host_tools: list[str] = Field(
        default_factory=list,
        description="Names of the agent's tools to run on the host.",
    )
    max_steps: int = Field(default=50, ge=1, description="Step budget of the run.")
    max_tokens: int | None = Field(default=None, description="Token budget of the run.")
    max_llm_calls: int | None = Field(
        default=None, description="Budget of model calls of the run."
    )

    @model_validator(mode="after")
    def _one_entry_point(self) -> AntAgentOptions:
        if (self.agent is None) == (self.run is None):
            raise ValueError("Give one of `agent` and `run`")
        return self

    @field_validator("host_tools", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        return _parts(value.split(",")) if isinstance(value, str) else value

    @field_validator("requirements", mode="before")
    @classmethod
    def _split_requirements(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return _parts(_NEXT_REQUIREMENT.split(value))


class AntAgent(HarborAgent):
    """Runs ant-ai agents on Harbor tasks.

    The agent runs on the host and its tools in the task's container, so it works
    under any network policy and no API key enters the container:

        harbor run -p <tasks> -a ant_ai.sandbox.integrations.harbor:AntAgent \\
            --ak agent=my_project.agent:agent

    Or, for a team, a pipeline or agents built per task, a function that gets
    the instruction and the task's `Sandbox`, and returns the answer:

        --ak run=my_project.team:run

    Its agents count towards the budgets once passed through `metered`.
    `--model` answers the calls of the agents and their nested agents with that
    LiteLLM model instead of their own. A spent budget ends the run normally, so
    the work done is still scored.
    """

    DEFAULT_SETUP_TIMEOUT_SEC = 1800.0
    options_model = AntAgentOptions

    @staticmethod
    def name() -> str:
        return "ant-ai"

    def version(self) -> str:
        return version("ant-ai")

    async def setup(self, environment: BaseEnvironment) -> None:
        options = self._options
        # `network=True` asks for no guarantee: the task's policy stays in force,
        # and may only start to apply after the setup.
        self._sandbox = Sandbox(
            HarborBackend(environment),
            network=True,
            project=options.project,
            requirements=options.requirements,
        )
        await self._sandbox.__aenter__()
        if options.agent is not None:
            await self._sandbox.install()

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        options = self._options
        meter = Meter(
            max_tokens=options.max_tokens, max_llm_calls=options.max_llm_calls
        )
        llm = None if self.model_name is None else LiteLLMChat(self.model_name)
        token = _run.set((meter, llm))
        stopped = "error"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        try:
            if options.run is not None:
                function = import_function(self._sandbox.project, options.run)
                await function(instruction, self._sandbox)
                stopped = "finished"
            else:
                stopped = await self._run_agent(instruction, options)
        except asyncio.CancelledError:
            stopped = "cancelled"
            raise
        except BudgetExceededError as exc:
            stopped = str(exc)
        finally:
            _run.reset(token)
            report(meter, context)
            context.metadata = {
                "stopped": stopped,
                "llm_calls": meter.calls,
                "usage_by_agent": {
                    name: vars(usage) for name, usage in meter.by_agent.items()
                },
            }
            await self._sandbox.__aexit__(None, None, None)

    async def _run_agent(self, instruction: str, options: AntAgentOptions) -> str:
        """Run the agent of `options`; return how it ended."""
        assert options.agent is not None
        agent = metered(
            self._sandbox.agent(options.agent, host_tools=options.host_tools)
        )
        state = State(messages=[Message(role="user", content=instruction)])
        ended = "finished"
        with (self.logs_dir / "events.jsonl").open("w", encoding="utf-8") as log:
            async with aclosing(
                agent.stream(state, max_steps=options.max_steps)
            ) as events:
                async for event in events:
                    log.write(event.model_dump_json() + "\n")
                    log.flush()
                    if isinstance(event, MaxStepsReachedEvent):
                        ended = "max_steps"
        return ended

    @property
    def _options(self) -> AntAgentOptions:
        if not isinstance(self.options, AntAgentOptions):
            raise TypeError("AntAgent needs the options of AntAgentOptions")
        return self.options


_run: ContextVar[tuple[Meter, ChatLLM | None] | None] = ContextVar("run", default=None)


def metered(agent: BaseAgent) -> BaseAgent:
    """A copy of `agent` whose model calls, and its nested agents', count towards
    the budgets of the `AntAgent` run in progress; `agent` itself outside one.

    The copy is answered by `--model` when it is given.
    """
    current = _run.get()
    if current is None:
        return agent
    meter, llm = current
    return metered_agent(agent, meter, llm)
