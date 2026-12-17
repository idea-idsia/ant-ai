from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import shlex
import tarfile
import tempfile
import uuid
from asyncio.subprocess import Process
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import IO

from loguru import logger

from ant_ai.core._sync import finish
from ant_ai.environment._output import Capture, collect
from ant_ai.environment.protocol import (
    DEFAULT_MAX_OUTPUT,
    Command,
    ExecResult,
    TerminalCommand,
)
from ant_ai.environment.shell import ShellEnvironment
from ant_ai.sandbox.archive import owned_by
from ant_ai.sandbox.integrations._egress import Egress
from ant_ai.sandbox.integrations._tied import READY, remove_container, run_tied
from ant_ai.sandbox.process import kill, require_success, run, spawn
from ant_ai.sandbox.protocol import Network, SandboxError, SandboxUnavailableError

_LABEL = "ant-ai.sandbox"
_VOLUME = "volume"
_HOLD = "hold"
_NETWORK = "network"
_SNAPSHOT = "snapshot"
_HOLD_LIFETIME = timedelta(hours=1)
_FILLED = ".filled"
# Kills the processes with the variable `$1`, until none is left. It waits for the
# first, as the program may only just be starting.
_STOP = """found= tries=0
while [ "$tries" -lt 50 ]; do
  pids=$(grep -ls -e "$1" /proc/[0-9]*/environ | cut -d / -f 3)
  if [ -n "$pids" ]; then found=1; kill -KILL $pids 2>/dev/null
  elif [ -n "$found" ]; then exit 0; fi
  tries=$((tries + 1))
  sleep 0.1
done
exit 1
"""
# The main process of the container: ends with its input, or after `$1` seconds.
_MAIN = f'(sleep "$1"; kill $$) & echo {READY}; read -r _'
_KILL_TIMEOUT = 10.0
_PID_MARK = "ant-ai-pid:"
_CHUNK = 1 << 20
# Docker refuses a longer line in an `--env-file`.
_MAX_ENV_LINE = 60_000
_ARCHITECTURES: dict[str, str] = {"amd64": "x86_64", "arm64": "aarch64"}

DEFAULT_CAP_DROP: tuple[str, ...] = ("AUDIT_WRITE", "MKNOD", "NET_RAW", "SETFCAP")
"""Capabilities of Docker's default set that ordinary work does not need."""


class DockerBackend(ShellEnvironment):
    """A sandbox in a Docker container, driven through the `docker` command.

    Args:
        image: Image to run; pulled if it is missing.
        workdir: Directory the commands work in, created if it is missing.
        env: Variables set in the container.
        mounts: Host paths to mount, with their path in the container. The sandbox
            can change them, unless that path ends with `:ro`.
        user: User to run as; the image's own if None.
        platform: Platform of the image, e.g. `linux/amd64`.
        cpus: Limit on the CPUs used.
        memory: Limit on the memory used, e.g. `8g`.
        pids_limit: Limit on the number of processes.
        cap_drop: Linux capabilities to drop.
        runtime: OCI runtime, e.g. `runsc` for gVisor.
        executable: The `docker` command to call.
        max_lifetime: Seconds after which the container stops by itself. It also
            does when this process ends.

    Raises:
        SandboxError: A mount would give the container access to a Docker socket.
    """

    def __init__(
        self,
        image: str,
        *,
        workdir: str = "/workspace",
        env: Mapping[str, str] | None = None,
        mounts: Mapping[str | Path, str] | None = None,
        user: str | None = None,
        platform: str | None = None,
        cpus: float | None = None,
        memory: str | None = None,
        pids_limit: int = 4096,
        cap_drop: Sequence[str] = DEFAULT_CAP_DROP,
        runtime: str | None = None,
        executable: str = "docker",
        max_lifetime: float = 12 * 3600,
    ) -> None:
        self.image: str = image
        self.name: str = f"ant-ai-{uuid.uuid4().hex[:12]}"
        self._workdir: str = workdir
        self._env: dict[str, str] = dict(env or {})
        self._mounts: dict[Path, str] = {
            Path(source).expanduser().resolve(): target
            for source, target in (mounts or {}).items()
        }
        self._read_only: set[str] = set()
        for source, target in self._mounts.items():
            if target.endswith(":ro"):
                self._mounts[source] = target.removesuffix(":ro")
                self._read_only.add(self._mounts[source])
        self._user: str | None = user
        self._platform: str | None = platform
        self._cpus: float | None = cpus
        self._memory: str | None = memory
        self._pids_limit: int = pids_limit
        self._cap_drop: tuple[str, ...] = tuple(cap_drop)
        self._runtime: str | None = runtime
        self._executable: str = executable
        self._max_lifetime: int = int(max_lifetime)
        self._volumes: dict[str, str] = {}
        self._holds: list[str] = []
        self._owner: tuple[int, int] = (0, 0)
        self._running: bool = False
        self._client: Process | None = None
        self._egress: Egress | None = None
        self._image_ready: bool = False
        for source in self._mounts:
            _refuse_docker_socket(source)

    @property
    def workdir(self) -> str:
        return self._workdir

    async def start(self, *, network: Network) -> None:
        if self._running:
            raise SandboxError(f"Container {self.name} is already running")
        for source in self._mounts:
            if not source.exists():
                raise SandboxError(f"Mounted path does not exist: {source}")
        if self._mounts:
            endpoint: str = await self._endpoint()
            for source in self._mounts:
                _refuse_docker_socket(source, endpoint)
        await self._ensure_image()
        self._running = True
        try:
            if not isinstance(network, bool):
                self._egress = Egress(
                    self.name,
                    network,
                    docker=self._docker,
                    executable=self._executable,
                    label=f"{_LABEL}={_NETWORK}",
                    lifetime=self._max_lifetime,
                )
                await self._egress.open()
            with _env_file(self._container_env) as (env_args, client_env):
                # Interrupted halfway, `docker run` could leave a container behind.
                await finish(self._run_main(
                    *self._run_args(network is True), *env_args, env=client_env
                ))  # fmt: skip
            await self._release_volumes()
            await self._prepare_workdir()
        except BaseException:
            await self.close()
            raise

    async def _run_main(self, *args: str, env: dict[str, str]) -> None:
        self._client = await run_tied(
            self._executable, *args, "--entrypoint", "sh", self.image,
            "-c", _MAIN, "sh", str(self._max_lifetime), env=env,
        )  # fmt: skip

    @property
    def _container_env(self) -> dict[str, str]:
        return {**(self._egress.env if self._egress else {}), **self._env}

    async def _endpoint(self) -> str:
        """The address of the engine in use, from `docker context`."""
        # Other engines with the same command, such as Podman, have no contexts.
        with suppress(SandboxError):
            return await self._docker(
                "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
            )
        return ""

    def _run_args(self, network: bool) -> list[str]:
        args: list[str] = [
            "--rm", "--init",
            "--name", self.name,
            "--label", f"{_LABEL}=container",
            "--workdir", self._workdir,
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(self._pids_limit),
        ]  # fmt: skip
        for capability in self._cap_drop:
            args += ["--cap-drop", capability]
        if not network:
            args += ["--network", self._egress.network if self._egress else "none"]
        limits: dict[str, str | float | None] = {
            "--user": self._user,
            "--platform": self._platform,
            "--cpus": self._cpus,
            "--memory": self._memory,
            # The same, or Docker allows as much again in swap.
            "--memory-swap": self._memory,
            "--runtime": self._runtime,
        }
        for option, value in limits.items():
            if value is not None:
                args += [option, str(value)]
        for source, target in self._mounts.items():
            options = ["readonly"] if target in self._read_only else []
            args += ["--mount", _mount("bind", str(source), target, *options)]
        for volume, target in self._volumes.items():
            args += ["--mount", _mount("volume", volume, target, "readonly")]
        return args

    async def _prepare_workdir(self) -> None:
        ids: ExecResult = await self.exec("id -u && id -g && { test -w . && echo w; }")
        fields: list[str] = ids.out.split()
        if len(fields) < 2:
            raise SandboxError(f"No usable shell in {self.image}: {ids.err.strip()}")
        uid, gid, *writable = fields
        self._owner = (int(uid), int(gid))
        # Docker creates a missing workdir as root: hand an empty one to the user.
        mounted = map(PurePosixPath, self._mounts.values())
        if PurePosixPath(self._workdir) in mounted:
            return
        if (await self.exec("ls -A")).out.strip():
            logger.warning(
                "sandbox: {} already holds files of the image {}, which the agent "
                "can see: pass another `workdir` if they must stay hidden",
                self._workdir,
                self.image,
            )
        if not writable:
            given: ExecResult = await self.exec(
                f'test -n "$(ls -A .)" || chown {uid}:{gid} .', user="root"
            )
            if given.returncode != 0:
                logger.warning(
                    "sandbox: user {} cannot write to {}: {}",
                    uid,
                    self._workdir,
                    given.err.strip(),
                )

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
        argv: list[str] = (
            ["sh", "-c", command] if isinstance(command, str) else [*command]
        )
        # `docker exec` makes the shell the leader of a new process group.
        # Killing the client leaves that group running, so learn its ID first.
        wrapper = f'echo "{_PID_MARK}$$" >&2; exec "$@"'
        as_user: list[str] = ["--user", user] if user is not None else []
        given: list[str] = ["--interactive"] if stdin is not None else []
        workdir: str = self._absolute(cwd) if cwd else self._workdir
        limit: int = DEFAULT_MAX_OUTPUT if max_output is None else max_output
        out, err = Capture(limit), Capture(limit)
        with _env_file(env or {}) as (env_args, client_env):
            process: Process = await self._spawn(
                "exec", *given, "--workdir", workdir, *as_user, *env_args,
                self.name, "sh", "-c", wrapper, "sh", *argv,
                env=client_env, stdin=stdin is not None,
            )  # fmt: skip
            group: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            early = bytearray()
            reading = asyncio.gather(
                collect(process.stdout, out, on_output),
                _read_group(process.stderr, err, group, early, on_output),
            )
            timed_out = False
            try:
                try:
                    async with asyncio.timeout(timeout):
                        await _feed(process, stdin)
                        # Read on while it is killed: `wait` returns once the pipes close.
                        await asyncio.shield(reading)
                        returncode: int | None = await process.wait()
                except TimeoutError:
                    timed_out, returncode = True, None
                    await finish(self._kill(process, group, as_user))
            except BaseException:
                await finish(self._kill(process, group, as_user))
                raise
            finally:
                reading.cancel()
                with suppress(asyncio.CancelledError):
                    await reading
        if not group.done() and not timed_out:
            reason: str = (
                early.decode(errors="replace").strip()
                or err.value.decode(errors="replace").strip()
            )
            if not await self.alive():
                raise SandboxUnavailableError(
                    f"Container {self.name} is gone: {reason}"
                )
            raise SandboxError(f"Could not run a command in {self.name}: {reason}")
        return ExecResult(
            stdout=out.value,
            stderr=err.value,
            returncode=returncode,
            timed_out=timed_out,
            stdout_omitted=out.omitted,
            stderr_omitted=err.omitted,
        )

    async def alive(self) -> bool:
        if not self._running:
            return False
        try:
            state: str = await self._docker(
                "container", "inspect", "--format", "{{.State.Running}}", self.name
            )
        except SandboxError:
            return False
        return state.strip() == "true"

    def terminal_command(self, command: str, cwd: str) -> TerminalCommand:
        as_user: list[str] = ["--user", self._user] if self._user is not None else []
        # Killing the client leaves the program running: the variable, which what
        # the program starts inherits, is how `stop` finds them.
        mark = f"ANT_AI_TERMINAL={uuid.uuid4().hex}"
        return TerminalCommand(
            start=[
                self._executable, "exec", "--interactive", "--tty", "--env", mark,
                "--workdir", self._absolute(cwd), *as_user,
                self.name, "sh", "-c", command,
            ],
            stop=[
                self._executable, "exec", *as_user,
                self.name, "sh", "-c", _STOP, "sh", mark,
            ],
        )  # fmt: skip

    async def _kill(
        self, process: Process, group: asyncio.Future[str], as_user: list[str]
    ) -> None:
        """Kill the process group of an `exec` and its `docker` client."""
        with suppress(TimeoutError, SandboxError):
            async with asyncio.timeout(_KILL_TIMEOUT):
                pid: int = int(await asyncio.shield(group))
                await self._docker(
                    "exec", *as_user, self.name,
                    "sh", "-c", f"kill -KILL -{pid} 2>/dev/null || true",
                )  # fmt: skip
        await kill(process)

    async def upload(self, source: Path, target: str) -> None:
        source = source.resolve(strict=True)
        target = self._absolute(target)
        directory: str = (
            target if source.is_dir() else str(PurePosixPath(target).parent)
        )
        await self._make_directory(directory)
        name: str = "." if source.is_dir() else PurePosixPath(target).name
        await self._copy_in(self.name, source, directory, name, owner=self._owner)

    def _absolute(self, path: str) -> str:
        """`path` from the workdir, as in `exec`; `docker cp` starts from the root."""
        return str(PurePosixPath(self._workdir) / path)

    async def _make_directory(self, directory: str) -> None:
        command: str = f"mkdir -p -- {shlex.quote(directory)}"
        if (await self.exec(command)).returncode != 0:
            made: ExecResult = await self.exec(command, user="root")
            if made.returncode != 0:
                raise SandboxError(f"Cannot create {directory}: {made.err.strip()}")

    async def download(self, source: str, target: Path) -> None:
        source = self._absolute(source)
        # `docker cp` takes a relative path with a colon for one in a container.
        target = target.absolute()
        is_dir: ExecResult = await self.exec(f"test -d {shlex.quote(source)}")
        if is_dir.returncode == 0:
            target.mkdir(parents=True, exist_ok=True)
            await self._docker("cp", f"{self.name}:{source.rstrip('/')}/.", str(target))
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        await self._docker("cp", "--follow-link", f"{self.name}:{source}", str(target))

    async def snapshot(self, name: str | None = None) -> str:
        """Save the container's files as the image `name`; see `Sandbox.snapshot`.

        The variables given to the container are not saved, as they may be secrets.
        """
        if not self._running:
            raise SandboxError(f"Container {self.name} is not running")
        if self._mounts:
            logger.warning(
                "sandbox: a snapshot does not hold what is mounted: {}",
                ", ".join(self._mounts.values()),
            )
        image: str = name or f"ant-ai-snapshot:{uuid.uuid4().hex[:12]}"
        before: list[str] = json.loads(
            await self._docker(
                "image", "inspect", "--format", "{{json .Config.Env}}", self.image
            )
        ) or []  # fmt: skip
        values = dict(entry.split("=", 1) for entry in before)
        changes = [f"LABEL {_LABEL}={_SNAPSHOT}"] + [
            f"ENV {key}={_quoted(values.get(key, ''))}" for key in self._container_env
        ]
        await finish(
            self._docker(
                "commit",
                *(arg for change in changes for arg in ("--change", change)),
                self.name,
                image,
            )
        )
        return image

    async def close(self) -> None:
        await finish(self._close())

    async def _close(self) -> None:
        running, self._running = self._running, False
        if running:
            await remove_container(self._executable, self.name)
        if self._client is not None:
            client, self._client = self._client, None
            await kill(client)
        if self._egress is not None:
            egress, self._egress = self._egress, None
            await egress.close()
        if self._holds:
            await self._release_volumes()

    async def architecture(self) -> str:
        """The image's architecture, as `uname -m` names it."""
        await self._ensure_image()
        architecture: str = (
            self._platform.split("/")[1]
            if self._platform
            else await self._docker(
                "image", "inspect", "--format", "{{.Architecture}}", self.image
            )
        ).strip()
        return _ARCHITECTURES.get(architecture, architecture)

    async def mount_volume(self, name: str, source: Path, target: str) -> None:
        """Mount `source` read-only at `target` from a volume, filled on first use.

        Call it before `start`. The volume outlives the container, so that
        later ones reuse it: `name` must identify the content of `source`.
        """
        await self._ensure_image()
        hold: str = f"{self.name}-hold{len(self._holds)}"
        self._holds.append(hold)
        platform: list[str] = ["--platform", self._platform] if self._platform else []
        # Docker never removes the volume of a container, even of one not started.
        await self._docker(
            "create", "--name", hold, "--label", f"{_LABEL}={_HOLD}",
            *platform, "--network", "none",
            # No copy: an image could fill the volume for every later sandbox.
            "--mount", _mount(
                "volume", name, target,
                f"volume-label={_LABEL}={_VOLUME}", "volume-nocopy",
            ),
            "--entrypoint", "sleep", self.image, "0",
        )  # fmt: skip
        if not await self._is_filled(hold, target):
            await self._copy_in(hold, source, target, ".", read_only=True)
            with tempfile.NamedTemporaryFile() as marker:
                await self._copy_in(hold, Path(marker.name), target, _FILLED)
        self._volumes[name] = target

    async def remove_volumes(
        self, unused: Callable[[str, datetime], bool], *, dry_run: bool = False
    ) -> list[str]:
        """See the function `remove_volumes`."""
        return await remove_volumes(
            unused, executable=self._executable, dry_run=dry_run
        )

    async def _is_filled(self, container: str, target: str) -> bool:
        try:
            await self._docker("cp", f"{container}:{target}/{_FILLED}", "-")
        except SandboxError:
            return False
        return True

    async def _copy_in(
        self,
        container: str,
        source: Path,
        directory: str,
        name: str,
        *,
        owner: tuple[int, int] = (0, 0),
        read_only: bool = False,
    ) -> None:
        with tempfile.TemporaryFile() as archive:
            # Packed first: a `docker cp` left waiting for input blocks the container.
            await asyncio.to_thread(
                _pack, archive, source, name, owner, read_only=read_only
            )
            process: Process = await self._spawn(
                "cp", "-", f"{container}:{directory}", stdin=True
            )
            await _send(process, archive)

    async def _release_volumes(self) -> None:
        holds, self._holds = self._holds, []
        for hold in holds:
            await remove_container(self._executable, hold)

    async def _ensure_image(self) -> None:
        if self._image_ready:
            return
        await self._find_image()
        self._image_ready = True

    async def _find_image(self) -> None:
        try:
            found: str = await self._docker(
                "image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", self.image
            )
        except SandboxError:
            found = ""
        if found and (self._platform or found.strip()).startswith(found.strip()):
            return
        platform: list[str] = ["--platform", self._platform] if self._platform else []
        # An image for several platforms: the one asked for may be there too.
        if found and platform:
            with suppress(SandboxError):
                await self._docker("image", "inspect", *platform, self.image)
                return
        logger.info("sandbox: pulling {}", self.image)
        await self._docker("pull", "--quiet", *platform, self.image)

    async def _spawn(
        self, *args: str, env: dict[str, str] | None = None, stdin: bool = False
    ) -> Process:
        return await spawn(self._executable, *args, env=env, stdin=stdin)

    async def _docker(self, *args: str, env: dict[str, str] | None = None) -> str:
        return await run(self._executable, *args, env=env)


async def remove_volumes(
    unused: Callable[[str, datetime], bool],
    *,
    executable: str = "docker",
    dry_run: bool = False,
) -> list[str]:
    """Remove the volumes made by `DockerBackend` that no container has.

    Args:
        unused: Whether to remove a volume, from its name and creation time.
        executable: The command to call.
        dry_run: Only return what would be removed.

    Returns:
        The names of the removed volumes.
    """
    await _remove_old_holds(executable, dry_run)
    if not dry_run:
        # Those of processes that died: Docker can only hold a few dozen.
        await run(
            executable, "network", "prune", "--force",
            "--filter", f"label={_LABEL}={_NETWORK}", "--filter", "until=1h",
        )  # fmt: skip
    listed: str = await run(
        executable, "volume", "ls", "--quiet",
        "--filter", f"label={_LABEL}", "--filter", "dangling=true",
    )  # fmt: skip
    removed: list[str] = []
    for name in listed.split():
        # One taken or removed meanwhile is no longer ours to remove.
        with suppress(SandboxError):
            created: str = await run(
                executable, "volume", "inspect", "--format", "{{.CreatedAt}}", name
            )
            if not unused(name, datetime.fromisoformat(created.strip())):
                continue
            if not dry_run:
                await run(executable, "volume", "rm", name)
            removed.append(name)
    return removed


async def _remove_old_holds(executable: str, dry_run: bool) -> None:
    """Remove the holds of processes that died before starting their container."""
    holds: str = await run(
        executable, "ps", "--all", "--filter", f"label={_LABEL}={_HOLD}",
        "--format", "{{.Names}}\t{{.CreatedAt}}",
    )  # fmt: skip
    for line in holds.splitlines():
        name, created = line.split("\t")
        since: datetime = datetime.strptime(created[:25], "%Y-%m-%d %H:%M:%S %z")
        if not dry_run and datetime.now(UTC) - since > _HOLD_LIFETIME:
            with suppress(SandboxError):
                await run(executable, "rm", "--force", name)


async def _read_group(
    stream: asyncio.StreamReader | None,
    capture: Capture,
    group: asyncio.Future[str],
    early: bytearray,
    on_output: Callable[[str], None] | None,
) -> None:
    """Read stderr to its end; `group` gets the process group ID written first.

    What the `docker` client prints before that ID goes to `early`.
    """
    if stream is None:
        return
    while not group.done():
        line: bytes = await stream.readline()
        if not line:
            return
        if line.startswith(_PID_MARK.encode()):
            group.set_result(line.decode().removeprefix(_PID_MARK).strip())
        else:
            early += line
    await collect(stream, capture, on_output)


async def _feed(process: Process, stdin: bytes | None) -> None:
    """Write `stdin` to the command and close its input."""
    if stdin is None or process.stdin is None:
        return
    with suppress(BrokenPipeError, ConnectionResetError):
        process.stdin.write(stdin)
        await process.stdin.drain()
    process.stdin.close()


@contextmanager
def _env_file(env: Mapping[str, str]) -> Generator[tuple[list[str], dict[str, str]]]:
    """Docker arguments for `env`, with no value among them.

    Values go to a private temporary file. Long ones and those with a line break,
    which such a file cannot hold, go through the environment of the `docker` client.
    """
    lines = {k: f"{k}={v}\n" for k, v in env.items()}
    unfit = {
        k: v
        for k, v in env.items()
        if "\n" in v or "\r" in v or len(lines[k].encode()) > _MAX_ENV_LINE
    }
    args = [arg for k in unfit for arg in ("--env", k)]
    if len(unfit) == len(env):
        yield args, unfit
        return
    with tempfile.NamedTemporaryFile(
        "w", prefix="ant-ai-env-", encoding="utf-8", delete_on_close=False
    ) as file:
        file.writelines(line for k, line in lines.items() if k not in unfit)
        file.close()
        yield [*args, "--env-file", file.name], unfit


def _quoted(value: str) -> str:
    """`value` for an `ENV` instruction, which expands variables in it."""
    escaped = re.sub(r'(["$\\])', r"\\\1", value)
    return f'"{escaped}"'


def _mount(kind: str, source: str, target: str, *options: str) -> str:
    """The value of `--mount`, which is a line of CSV."""
    line = io.StringIO()
    csv.writer(line, lineterminator="").writerow(
        [f"type={kind}", f"source={source}", f"target={target}", *options]
    )
    return line.getvalue()


def _refuse_docker_socket(source: Path, endpoint: str = "") -> None:
    """Raise if `source` is a socket, or a directory holding a container engine's socket.

    Args:
        source: The path to mount.
        endpoint: Address of the engine in use, if known.
    """
    if source.is_socket():
        raise SandboxError(f"Refusing to mount a socket: {source}")
    home: Path = Path.home()
    user_run = Path(f"/run/user/{os.getuid() if hasattr(os, 'getuid') else 0}")
    sockets: list[Path] = [
        Path("/var/run/docker.sock"),
        Path("/run/docker.sock"),
        Path("/run/podman/podman.sock"),
        user_run / "docker.sock",
        user_run / "podman/podman.sock",
        home / ".docker/run/docker.sock",
        home / ".docker/desktop/docker.sock",
        home / ".rd/docker.sock",
        home / ".orbstack/run/docker.sock",
        *home.glob(".colima/*/docker.sock"),
    ]
    for address in (os.environ.get("DOCKER_HOST", ""), endpoint.strip()):
        if address.startswith("unix://"):
            sockets.append(Path(address.removeprefix("unix://")))
    for socket in sockets:
        # The directory of the link and that of the socket it points to both reach it.
        for path in (socket.parent.resolve() / socket.name, socket.resolve()):
            if path.exists() and path.is_relative_to(source):
                raise SandboxError(
                    f"Refusing to mount {source}: it contains the Docker socket {path}"
                )


def _pack(
    archive: IO[bytes],
    source: Path,
    name: str,
    owner: tuple[int, int],
    *,
    read_only: bool = False,
) -> None:
    """Write `source` to `archive` as a tar, its files owned by `owner`."""
    with tarfile.open(fileobj=archive, mode="w") as tar:
        tar.add(source, arcname=name, filter=owned_by(owner, read_only=read_only))
    archive.seek(0)


async def _send(process: Process, archive: IO[bytes]) -> None:
    """Feed `archive` to `docker cp -`."""
    try:
        if process.stdin is None:
            raise SandboxError("docker cp has no input")
        with suppress(BrokenPipeError, ConnectionResetError):
            while chunk := await asyncio.to_thread(archive.read, _CHUNK):
                process.stdin.write(chunk)
                await process.stdin.drain()
        _, stderr = await process.communicate()
    except BaseException:
        await kill(process)
        raise
    require_success(process, "docker cp", stderr)
