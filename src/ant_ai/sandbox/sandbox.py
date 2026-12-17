from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from dotenv import dotenv_values
from loguru import logger

from ant_ai.core._sync import finish, require_no_loop
from ant_ai.environment.protocol import TerminalEnvironment
from ant_ai.sandbox.cache import DEFAULT_MAX_AGE, default_cache, remove_unused
from ant_ai.sandbox.installer import clean_daily
from ant_ai.sandbox.loop_thread import LoopThread
from ant_ai.sandbox.protocol import (
    SandboxError,
    SandboxUnavailableError,
    SnapshotBackend,
)
from ant_ai.sandbox.remote_agents import RemoteAgents

if TYPE_CHECKING:
    from datetime import timedelta
    from types import TracebackType

    from ant_ai.agent.base import BaseAgent
    from ant_ai.environment.protocol import Command, ExecResult, TerminalCommand
    from ant_ai.sandbox.protocol import Network, SandboxBackend

_HOST = re.compile(r"(\*\.)?[a-z0-9_-]+(\.[a-z0-9_-]+)*")


class Sandbox:
    """An isolated environment in which the tools of ordinary agents act.

    `agent()` places an agent in it: the agent and its model calls stay in this
    process, so it works while the sandbox has no network, and the keys stay out
    of it. `ShellTool` and `FilesystemTool` need only a POSIX shell in the image.
    Your own tools run inside, in a Python that is installed at their first call.

    It is also an `Environment`, to run commands and handle files yourself.

    Example:
        ```python
        from ant_ai.sandbox import Sandbox
        from ant_ai.tools.builtins import FilesystemTool, ShellTool

        coder = Agent(name="coder", system_prompt="...", llm=llm,
                      tools=[ShellTool(), FilesystemTool(), my_tool])

        async with Sandbox("python:3.14") as sandbox:
            answer = await sandbox.agent(coder).ainvoke(state)
            patch = (await sandbox.exec("git diff")).out
        ```

        In synchronous code:

        ```python
        with Sandbox("python:3.14") as sandbox:
            answer = sandbox.agent(coder).invoke(state)
            patch = sandbox.run(sandbox.exec("git diff")).out
        ```

    Args:
        backend: The environment, or the name of a Docker image for a
            `DockerBackend` with its defaults. The sandbox starts and closes it.
        network: Give the sandbox network access, or a list of the hosts it may
            reach over HTTP and HTTPS, where `*.example.com` stands for every
            subdomain. A backend that cannot guarantee it refuses to start.
        env: Variables for everything that runs in the sandbox, or the path of a
            `.env` file with them. The agent can read them. Only with the name of
            an image: give them to the backend otherwise.
        project: Directory of your code, whose dependencies your tools get. Defaults
            to the current one, or the nearest above it, with a `pyproject.toml`.
        requirements: Packages to install for your tools, on top of the project's
            own dependencies.
        include: Files and directories of the project that your tools need besides
            the modules they import, such as templates. The agent can read them.
        setup: Shell commands run as root, in order, once the sandbox starts,
            such as removing files the agent must not see.
        runtime: Install the runtime that `agent()` needs at the start, mounted
            read-only where the backend can, to keep the wait out of a timed run.
            Otherwise the first tool call of an agent of `agent()` installs it.

    Raises:
        SandboxError: At the start, a `setup` command failed or, with
            `runtime=True`, the image cannot run the runtime.
        ValueError: An entry of `network` is not the name of a host, or `env` is
            given with a backend.
        FileNotFoundError: There is no file `env`.
    """

    def __init__(
        self,
        backend: SandboxBackend | str,
        *,
        network: Network = False,
        env: Mapping[str, str] | str | Path | None = None,
        project: str | Path | None = None,
        requirements: Sequence[str] | None = None,
        include: Sequence[str] = (),
        setup: Sequence[str] = (),
        runtime: bool = False,
    ) -> None:
        if isinstance(backend, str):
            backend = _docker(backend, _variables(env))
        elif env is not None:
            raise ValueError("Give `env` to the backend, as it starts the sandbox")
        self.backend: SandboxBackend = backend
        self._network: Network = _checked(network)
        self._agents = RemoteAgents(
            self.backend,
            self,
            self._in_loop,
            project=project,
            requirements=requirements or (),
            include=include,
            models=bool(self._network),
        )
        self._opened: bool = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: LoopThread | None = None
        self._setup: tuple[str, ...] = tuple(setup)
        self._runtime: bool = runtime

    @property
    def project(self) -> Path:
        """Directory of your code, whose dependencies your tools get."""
        return self._agents.project

    @property
    def workdir(self) -> str:
        return self.backend.workdir

    async def __aenter__(self) -> Self:
        self._require_unopened()
        self._opened = True
        try:
            if self._runtime:
                await self._agents.prepare()
            else:
                await self._agents.prepare_ready()
            await self.backend.start(network=self._network)
            for command in self._setup:
                done = await self.backend.exec(command, user="root")
                if not done.ok:
                    raise SandboxError(
                        f"Setup command failed: {command}: {done.err.strip()}"
                    )
            if self._runtime:
                await self.install()
        except BaseException:
            await finish(self.backend.close())
            raise
        self._loop = asyncio.get_running_loop()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            await finish(self._close())
        finally:
            self._loop = None

    def _require_unopened(self) -> None:
        if self._opened:
            raise RuntimeError("A sandbox can only be opened once: create another one")

    async def _close(self) -> None:
        try:
            await self._agents.close()
        finally:
            try:
                await self.backend.close()
            finally:
                # Not at the start, where it would hold up the run.
                await clean_daily(default_cache(), self.backend)

    def __enter__(self) -> Self:
        require_no_loop("with Sandbox(...)", "async with Sandbox(...)")
        self._require_unopened()
        # In a thread, so that the agents can run in loops of their own.
        self._thread = LoopThread()
        try:
            return self._thread.complete(self.__aenter__())
        except BaseException:
            try:
                # An interrupt may come just after the backend has started.
                self._thread.complete(self._close())
            finally:
                self._stop_thread()
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._thread is None:
            return
        try:
            self._thread.complete(self.__aexit__(exc_type, exc, tb))
        finally:
            self._stop_thread()

    def run[T](self, coroutine: Coroutine[Any, Any, T]) -> T:
        """Wait for a coroutine of this sandbox, such as `exec()`, from synchronous code.

        It works from any thread but the one running the sandbox's event loop,
        however the sandbox was opened.

        Raises:
            RuntimeError: The sandbox is not open, or this is its loop's thread.
        """
        thread = self._thread
        loop = self._loop if thread is None else thread.loop
        if loop is None or not loop.is_running():
            coroutine.close()
            raise RuntimeError("The sandbox is not open")
        if _running_loop() is loop:
            coroutine.close()
            raise RuntimeError(
                "`run()` would block the sandbox's own event loop: use `await`"
            )
        if thread is not None:
            return thread.complete(coroutine)
        return asyncio.run_coroutine_threadsafe(coroutine, loop).result()

    def _stop_thread(self) -> None:
        if self._thread is not None:
            self._thread.stop()
        self._loop = self._thread = None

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
        """Run a command in the sandbox; see `Environment.exec`."""
        await self._in_loop(self._agents.ready())
        return await self._in_loop(
            self.backend.exec(
                command, stdin=stdin, cwd=cwd, env=env, user=user,
                timeout=timeout, max_output=max_output, on_output=on_output,
            )
        )  # fmt: skip

    async def read_file(self, path: str) -> bytes:
        """See `Environment.read_file`."""
        await self._in_loop(self._agents.ready())
        return await self._in_loop(self.backend.read_file(path))

    async def write_file(self, path: str, data: bytes) -> None:
        """See `Environment.write_file`."""
        await self._in_loop(self.backend.write_file(path, data))

    async def pack(
        self,
        path: str = ".",
        *,
        exclude: Sequence[str] = (),
        exclude_caches: bool = True,
    ) -> bytes:
        """See `Environment.pack`."""
        return await self._in_loop(
            self.backend.pack(path, exclude=exclude, exclude_caches=exclude_caches)
        )

    async def unpack(self, path: str, data: bytes) -> None:
        """See `Environment.unpack`."""
        await self._in_loop(self.backend.unpack(path, data))

    async def alive(self) -> bool:
        """Whether the sandbox still runs commands."""
        if self._loop is None or not self._loop.is_running():
            return False
        return await self._in_loop(self.backend.alive())

    def terminal_command(self, command: str, cwd: str) -> TerminalCommand:
        """See `TerminalEnvironment`.

        Raises:
            ValueError: The backend cannot run programs in a terminal.
        """
        if not isinstance(self.backend, TerminalEnvironment):
            raise ValueError(
                f"{type(self.backend).__name__} cannot run programs in a terminal"
            )
        return self.backend.terminal_command(command, cwd)

    async def snapshot(self, name: str | None = None) -> str:
        """Save the files of the sandbox, to start other sandboxes from them.

        Processes are not saved, nor is what tools hold in memory or what is in
        mounted directories.

        Args:
            name: Name of the Docker image to create; a new one by default.

        Returns:
            The image, for `Sandbox(image)` or `DockerBackend(image, ...)`.

        Raises:
            SandboxError: The backend cannot save its state, or failed to.
        """
        if not isinstance(self.backend, SnapshotBackend):
            raise SandboxError(
                f"{type(self.backend).__name__} cannot save the state of a sandbox"
            )
        return await self._in_loop(self.backend.snapshot(name))

    async def upload(self, source: str | Path, target: str) -> None:
        """Copy a file, or the contents of a directory, into the sandbox."""
        await self._in_loop(self.backend.upload(Path(source), target))

    async def download(self, source: str, target: str | Path) -> None:
        """Copy a file, or the contents of a directory, out of the sandbox.

        What it copies is untrusted, and may hold links to other host paths.
        """
        await self._in_loop(self.backend.download(source, Path(target)))

    def agent(
        self, agent: BaseAgent | str, *, host_tools: Iterable[str] = ()
    ) -> BaseAgent:
        """A copy of `agent` whose tools run in this sandbox.

        It is an ordinary agent: it runs here, with its hooks, model calls, memory
        and plan, while its tools and those of its nested agents run in the sandbox.
        Your own tools share one process there, which keeps their state, also
        between calls of this method; if it dies, the model is told and another one
        starts. Tools given to the copy later run in the sandbox too, except those of
        MCP and A2A. A log line lists where each tool runs.

        Your tools are sent with the modules of yours that they import, which are
        imported in the sandbox, and the values they use from around them.

        Args:
            agent: The agent, or its import path, `module:attribute`.
            host_tools: Names of tools, of the agent or of a nested one, that run
                on the host instead. With the name of a nested agent, all of its
                tools do. The model decides their arguments, so do not trust them.

        Raises:
            TypeError: `agent` is the path of something else.
            ValueError: A name in `host_tools` is not one of its tools, or a tool
                that is not there cannot run in the sandbox: one of MCP, A2A or an
                editor, or one holding something live, such as a connection.
        """
        return self._agents.agent(agent, host_tools)

    async def _in_loop[T](self, coroutine: Coroutine[Any, Any, T]) -> T:
        """Await `coroutine` in the loop of the sandbox, from any loop."""
        if self._loop is None or not self._loop.is_running():
            coroutine.close()
            raise SandboxUnavailableError("The sandbox is closed")
        if asyncio.get_running_loop() is self._loop:
            return await coroutine
        return await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        )

    async def install(self) -> None:
        """Put the Python of your own tools in the sandbox.

        Their first call does it otherwise: call it first to leave that time out of
        the run.
        """
        await self._agents.install()


async def clean_runtimes(
    max_age: timedelta = DEFAULT_MAX_AGE,
    *,
    cache_dir: Path | None = None,
    executable: str = "docker",
    dry_run: bool = False,
) -> list[str]:
    """Remove the cached runtimes, and their Docker volumes, not used for `max_age`.

    What a sandbox or a build is using is never removed.

    Args:
        max_age: `timedelta(0)` removes everything not in use.
        cache_dir: Where the runtimes are kept; the user's cache by default.
        executable: The command to call for the volumes.
        dry_run: Only return what would be removed.

    Returns:
        The names of the removed directories and volumes.
    """
    from ant_ai.sandbox.integrations.docker import remove_volumes

    return await remove_unused(
        cache_dir or default_cache(),
        max_age,
        partial(remove_volumes, executable=executable),
        dry_run=dry_run,
    )


def _docker(image: str, env: Mapping[str, str]) -> SandboxBackend:
    from ant_ai.sandbox.integrations.docker import DockerBackend

    return DockerBackend(image, env=env)


def _variables(env: Mapping[str, str] | str | Path | None) -> dict[str, str]:
    """The variables to set, from a mapping or the `.env` file at a path."""
    if env is None:
        return {}
    if isinstance(env, (str, Path)):
        if not Path(env).is_file():
            raise FileNotFoundError(f"There is no file {env} with variables")
        values = {k: v for k, v in dotenv_values(env).items() if v is not None}
    else:
        values = dict(env)
    if values:
        logger.info("sandbox: the agent can read {}", ", ".join(sorted(values)))
    return values


def _checked(network: Network) -> Network:
    """`network`, its hosts in lower case and an empty list as False."""
    if isinstance(network, bool):
        return network
    if isinstance(network, str):
        raise ValueError(f"`network` takes a list of hosts: ['{network}']")
    hosts = tuple(host.lower() for host in network)
    for host in hosts:
        if not _HOST.fullmatch(host):
            raise ValueError(f"'{host}' is not a host name, such as 'pypi.org'")
    return hosts or False


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None
