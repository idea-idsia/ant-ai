"""Places agents in a sandbox: they run here, and their tools act there."""

from __future__ import annotations

import asyncio
from functools import cached_property
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from ant_ai.agent.agent_tool import AgentSource, agent_tree
from ant_ai.agent.base import BaseAgent
from ant_ai.agent.subagent import SubagentTool
from ant_ai.environment.protocol import TerminalEnvironment
from ant_ai.sandbox.builder import RuntimeBuilder
from ant_ai.sandbox.imports import import_from
from ant_ai.sandbox.installer import RuntimeInstaller, copy_files
from ant_ai.sandbox.project import find_project_root
from ant_ai.sandbox.remote_tools import RemoteTool, ToolClient, remote_tool
from ant_ai.sandbox.shipping import ship
from ant_ai.sandbox.sources import Sources
from ant_ai.tools.builtins.filesystem_tool import FilesystemTool
from ant_ai.tools.tool import Tool

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Iterable, Sequence

    from ant_ai.core.types import InvocationContext
    from ant_ai.environment.protocol import Environment
    from ant_ai.sandbox.protocol import SandboxBackend
    from ant_ai.skills.protocol import AgentSkill


class RemoteAgents:
    """The agents whose tools act in one sandbox.

    Nothing is copied or built before it is needed: tools that only run commands and
    handle files need neither code nor the runtime.

    Args:
        backend: The sandbox.
        env: The sandbox, as the tools bound to it use it, from any loop.
        in_loop: Awaits a coroutine in the sandbox's event loop, from any loop.
        project: Directory of the user's code; found from the current one if None.
        requirements: Packages to install on top of the project's dependencies.
        include: Files of the project to copy besides what the tools import.
        models: Whether tools may call models from the sandbox.
    """

    def __init__(
        self,
        backend: SandboxBackend,
        env: Environment,
        in_loop: Callable[[Coroutine[Any, Any, Any]], Awaitable[Any]],
        *,
        project: str | Path | None,
        requirements: Sequence[str],
        include: Sequence[str],
        models: bool,
    ) -> None:
        self._backend: SandboxBackend = backend
        self._env: Environment = env
        self._in_loop: Callable[[Coroutine[Any, Any, Any]], Awaitable[Any]] = in_loop
        self._given: Path | None = None if project is None else Path(project).resolve()
        # The directory may change before the project is needed.
        self._cwd: Path = Path.cwd()
        self._requirements: tuple[str, ...] = tuple(requirements)
        self._include: tuple[str, ...] = tuple(include)
        self._models: bool = models
        self._installed: bool = False
        self._installing = asyncio.Lock()
        self._copying = asyncio.Lock()
        self._copied: bool = False
        self._skills_wait: bool = False
        self._keys = map(str, count(1))
        # By the ID of the original, which is kept so that the ID stays its own.
        self._sent: dict[int, tuple[Tool, str]] = {}
        self._bound: dict[int, tuple[Tool, dict[str | None, Tool]]] = {}

    @cached_property
    def project(self) -> Path:
        """Directory of the user's code: the one given, else the nearest from the
        current one up with a `pyproject.toml`, else the current one."""
        return self._given or (find_project_root(self._cwd) or self._cwd).resolve()

    @cached_property
    def _installer(self) -> RuntimeInstaller:
        return RuntimeInstaller(
            RuntimeBuilder(self.project, requirements=self._requirements)
        )

    @cached_property
    def _sources(self) -> Sources:
        return Sources(self.project, self._include)

    @cached_property
    def _client(self) -> ToolClient:
        return ToolClient(
            self._backend,
            self.install,
            self._copy_sources,
            self._sources,
            models=self._models,
        )

    async def prepare(self) -> None:
        """Have the runtime mounted, where the backend can; call it before the start."""
        await self._installer.prepare(self._backend)

    async def prepare_ready(self) -> None:
        """Have the runtime mounted if that takes no time: an earlier sandbox used it."""
        if (self.project / "pyproject.toml").is_file():
            await self._installer.prepare_ready(self._backend)

    async def install(self) -> None:
        """Put the runtime in the started sandbox, once."""
        async with self._installing:
            if not self._installed:
                await self._installer.install(self._backend)
                self._installed = True

    async def ready(self) -> None:
        """Copy the skills that placed agents may read, if any is missing."""
        if self._skills_wait:
            await self._copy_sources()
            self._skills_wait = False

    def agent(self, agent: BaseAgent | str, host_tools: Iterable[str]) -> BaseAgent:
        """See `Sandbox.agent`."""
        if isinstance(agent, str):
            agent = _load_agent(agent, self.project)
        names = set(host_tools)
        placement = _Placement(self, names)
        copy = placement.agent(agent, [])
        if unknown := names - placement.found:
            raise ValueError(
                f"{agent.name} and its agents have no tool {', '.join(sorted(unknown))}"
            )
        placement.finish(agent.name)
        return copy

    def place_later(self, tool: Tool) -> list[Tool]:
        """Place a tool given to an agent of this sandbox after it was placed.

        One that only runs on the host stays there: whoever adds it, such as a
        server with the tools of its client, chose it for this agent.
        """
        placement = _Placement(self, set(), later=True)
        placed = [
            placement.tool(method, [method.name or ""])
            for method in (tool._expand_namespace() if tool.is_namespace else [tool])
        ]
        placement.finish(tool.name or "a tool")
        return placed

    async def close(self) -> None:
        """Stop the tools and the programs they started."""
        if "_client" in self.__dict__:
            await self._client.close()

    def bound(self, tool: Tool, owner: Tool, folders: dict[Path, Path]) -> Tool | None:
        """`tool`, acting on the sandbox from here, if that is all it needs."""
        if id(owner) not in self._bound:
            terminal = isinstance(self._backend, TerminalEnvironment)
            copy = owner._bind_to(self._env, terminal=terminal)
            if copy is None:
                return None
            if isinstance(copy, FilesystemTool):
                copy.read_only_dirs = _moved(copy.read_only_dirs, folders)
            methods = {method.name: method for method in copy._expand_namespace()}
            self._bound[id(owner)] = (owner, methods)
        return self._bound[id(owner)][1].get(tool.name)

    def key(self, owner: Tool) -> tuple[str, bool]:
        """The key of a tool that runs in the sandbox, and whether it is new."""
        if id(owner) in self._sent:
            return self._sent[id(owner)][1], False
        return next(self._keys), True

    def send(self, tools: dict[str, Tool], folders: dict[Path, Path]) -> None:
        """Pack `tools` for the worker, by key.

        Raises:
            ValueError: One of them cannot leave this process.
        """
        packed = {key: _with_folders(tool, folders) for key, tool in tools.items()}
        shipment = ship(packed)
        self._sources.add_modules(shipment.modules)
        self._client.define(packed, shipment)
        self._sent |= {id(tool): (tool, key) for key, tool in tools.items()}
        for function, values in shipment.values.items():
            logger.info(
                "sandbox: sent along with {}: {}", function, ", ".join(sorted(values))
            )

    def add_skill(self, folder: Path) -> Path:
        """The place in the sandbox of a skill's folder."""
        self._skills_wait = True
        return type(folder)(self._sources.add_folder(folder))

    async def call(
        self,
        key: str,
        name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: InvocationContext | None,
    ) -> Any:
        return await self._in_loop(self._client.call(key, name, args, kwargs, ctx))

    async def _copy_sources(self) -> None:
        async with self._copying:
            files = self._sources.take()
            if not files:
                return
            try:
                await copy_files(self._backend, files, first=not self._copied)
            except BaseException:
                self._sources.give_back()
                raise
            self._copied = True
            logger.info(
                "sandbox: copied from {}: {}", self.project, _shortened(list(files))
            )


class _Placement:
    """Places the tools of one agent and its nested ones.

    Args:
        agents: The sandbox's agents.
        host_tools: Names of the tools that stay.
        later: Whether the tools come after the agent was placed.
    """

    def __init__(
        self, agents: RemoteAgents, host_tools: set[str], *, later: bool = False
    ) -> None:
        self._agents: RemoteAgents = agents
        self._host_tools: set[str] = host_tools
        self._later: bool = later
        self._folders: dict[Path, Path] = {}
        self._new: dict[int, tuple[Tool, str]] = {}
        self.found: set[str] = set()
        self._inside: list[str] = []
        self._outside: list[str] = []
        self._refused: list[str] = []

    def agent(self, agent: BaseAgent, path: list[str]) -> BaseAgent:
        if not path:
            # First, as a tool may read the skills of any of the agents.
            for nested in agent_tree(agent):
                for skill in nested._skills:
                    folder = self._agents.add_skill(skill.skill_dir)
                    self._folders[skill.skill_dir] = folder
        placed = agent.model_copy()
        placed._skills = [self._skill(skill) for skill in agent._skills]
        # Not for `_with_tools`: the tools it registers are placed here.
        placed._place = None
        self.found |= {
            t.name for t in agent.registry.tools if t.name in self._host_tools
        }
        copy = placed._with_tools(
            lambda tool: self.tool(tool, [*path, tool.name or ""])
        )
        copy._place = self._agents.place_later
        return copy

    def tool(self, tool: Tool, path: list[str]) -> Tool:
        source = tool._source
        owner = source if isinstance(source, Tool) else tool
        name = "/".join(path)
        if tool.name in self._host_tools or type(owner).part_of_agent:
            self._outside.append(name)
            return tool
        if type(owner).host_only:
            (self._outside if self._later else self._refused).append(name)
            return tool
        if isinstance(source, AgentSource):
            return source.rebuild(self.agent(source.agent, path))
        if isinstance(owner, SubagentTool):
            return tool
        self._inside.append(name)
        if tool.is_host_only or isinstance(tool, RemoteTool):
            return tool
        bound = self._agents.bound(tool, owner, self._folders)
        if bound is not None:
            return bound
        return remote_tool(tool, self._key(owner), self._agents.call)

    def finish(self, name: str) -> None:
        """Send the tools that run in the sandbox, and log where each one is.

        Raises:
            ValueError: One of them cannot run there.
        """
        if self._refused:
            raise ValueError(
                f"{', '.join(self._refused)} cannot run in the sandbox: name in "
                "`host_tools` what may run outside it"
            )
        if self._new:
            tools = {key: tool for tool, key in self._new.values()}
            try:
                self._agents.send(tools, self._folders)
            except ValueError as exc:
                raise ValueError(
                    f"Not every tool can run in the sandbox: {exc}. Create it inside "
                    "the tool, or name the tool in `host_tools` to run it outside"
                ) from exc
        logger.info(
            "sandbox: tools of {}: in the sandbox: {}; on the host, not isolated: {}",
            name,
            ", ".join(self._inside) or "none",
            ", ".join(self._outside) or "none",
        )

    def _key(self, owner: Tool) -> str:
        if id(owner) in self._new:
            return self._new[id(owner)][1]
        key, new = self._agents.key(owner)
        if new:
            self._new[id(owner)] = (owner, key)
        return key

    def _skill(self, skill: AgentSkill) -> AgentSkill:
        """`skill`, at its path in the sandbox."""
        folder = self._folders[skill.skill_dir]
        scripts = [
            folder / script.relative_to(skill.skill_dir) for script in skill.scripts
        ]
        return skill.model_copy(update={"skill_dir": folder, "scripts": scripts})


def _with_folders(tool: Tool, folders: dict[Path, Path]) -> Tool:
    """`tool`, finding the skills where they are in the sandbox."""
    if not isinstance(tool, FilesystemTool):
        return tool
    dirs = _moved(tool.read_only_dirs, folders)
    return tool.model_copy(update={"read_only_dirs": dirs})


def _moved(directories: list[Path], folders: dict[Path, Path]) -> list[Path]:
    return [folders.get(directory, directory) for directory in directories]


def _shortened(names: list[str], most: int = 10) -> str:
    more = len(names) - most
    return ", ".join(names[:most]) + (f" and {more} more" if more > 0 else "")


def _load_agent(path: str, project: Path) -> BaseAgent:
    """Import the agent at `path`, with `project` importable."""
    agent = import_from(project, path)
    if not isinstance(agent, BaseAgent):
        raise TypeError(f"'{path}' is a {type(agent).__name__}, not an agent")
    return agent
