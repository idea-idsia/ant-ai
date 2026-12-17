"""Docker networks from which only an allowlist of hosts can be reached."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from ant_ai.core._sync import finish
from ant_ai.sandbox.integrations import _proxy
from ant_ai.sandbox.integrations._tied import remove_container, run_tied
from ant_ai.sandbox.process import kill
from ant_ai.sandbox.protocol import SandboxError

if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import Awaitable, Callable, Sequence

# Not the sandbox's own image: an agent may have changed it before a snapshot.
_IMAGE = "python:3.14-alpine"
_ALIAS = "ant-ai-proxy"
_START_SECONDS = 30.0
# Docker 28. Older ones leave the host itself reachable from an internal network.
_MIN_API = (1, 48)
_ISOLATED = "com.docker.network.bridge.gateway_mode_ipv{}=isolated"


class Egress:
    """A network without a route out, and the proxy container that is its only exit.

    Args:
        name: Prefix of the names of the network and the container.
        allowed: Hosts to let through; `*.` stands for any subdomain.
        docker: Runs a `docker` command and returns its output.
        executable: The `docker` command, for the proxy.
        label: Label of what this creates.
        lifetime: Seconds after which the proxy stops by itself. It also does when
            this process ends; the network stays, without containers.
    """

    def __init__(
        self,
        name: str,
        allowed: Sequence[str],
        *,
        docker: Callable[..., Awaitable[str]],
        executable: str,
        label: str,
        lifetime: int,
    ) -> None:
        self.network: str = f"{name}-net"
        self._container: str = f"{name}-proxy"
        self._allowed: tuple[str, ...] = tuple(allowed)
        self._docker: Callable[..., Awaitable[str]] = docker
        self._executable: str = executable
        self._label: str = label
        self._client: Process | None = None
        self._lifetime: int = lifetime

    @property
    def env(self) -> dict[str, str]:
        """The variables that point programs to the proxy."""
        url = f"http://{_ALIAS}:{_proxy.PORT}"
        values = {
            "http_proxy": url,
            "https_proxy": url,
            "no_proxy": "localhost,127.0.0.1",
        }
        return values | {name.upper(): value for name, value in values.items()}

    async def open(self) -> None:
        """Create the network and start the proxy.

        Raises:
            SandboxError: Docker is too old, or either could not start.
        """
        await self._check_version()
        # Interrupted halfway, a command could leave behind what it creates.
        await finish(self._docker(
            "network", "create", "--internal", "--label", self._label,
            "--opt", _ISOLATED.format(4), "--opt", _ISOLATED.format(6), self.network,
        ))  # fmt: skip
        await self._ensure_image()
        await finish(self._run_proxy())
        await self._docker(
            "network", "connect", "--alias", _ALIAS, self.network, self._container
        )

    async def _ensure_image(self) -> None:
        try:
            await self._docker("image", "inspect", _IMAGE)
        except SandboxError:
            logger.info("sandbox: pulling {}", _IMAGE)
            await self._docker("pull", "--quiet", _IMAGE)

    async def _run_proxy(self) -> None:
        self._client = await run_tied(
            self._executable, "--rm", "--init", "--name", self._container,
            "--label", self._label, "--network", "bridge", "--user", "65534:65534",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--memory", "256m", "--pids-limit", "64", _IMAGE, "python", "-I", "-c",
            Path(_proxy.__file__).read_text(encoding="utf-8"),
            str(self._lifetime), *self._allowed, timeout=_START_SECONDS,
        )  # fmt: skip

    async def close(self) -> None:
        """Remove both; call it once the sandbox has left the network."""
        await remove_container(self._executable, self._container)
        try:
            await self._docker("network", "rm", self.network)
        except SandboxError as exc:
            if "not found" not in str(exc):
                logger.warning("sandbox: could not remove the network: {}", exc)
        if self._client is not None:
            client, self._client = self._client, None
            await kill(client)

    async def _check_version(self) -> None:
        version: str = (
            await self._docker("version", "--format", "{{.Server.APIVersion}}")
        ).strip()
        try:
            supported = tuple(map(int, version.split("."))) >= _MIN_API
        except ValueError:
            supported = False
        if not supported:
            raise SandboxError("A network allowlist needs Docker Engine 28 or later")
