"""Peer Provider 3: Docker Sandbox launcher via host Docker CLI.

Launches stateful simulator Docker images (self-contained or base image +
mounted assets/packages) with hardened isolation defaults, waits for HTTP
``/healthz`` and ``/readyz``, and exposes the unified :class:`SandboxEnv`
interface for RL training and closed-book inference.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from robosandbox_api.base_env.protocol import (
    ErrorCode,
    SandboxError,
    SandboxStartupError,
)
from robosandbox_api.base_env.rpc.client import AsyncRpcEnv, RpcConfig, RpcEnv

# Canonical container environment variable contract injected by `start_docker()`.
STANDARD_CONTAINER_ENV_KEYS: frozenset[str] = frozenset(
    {
        "ROBOSANDBOX_HOST",
        "ROBOSANDBOX_PORT",
        "ROBOSANDBOX_REQUIRE_AUTH",
        "ROBOSANDBOX_AUTH_TOKEN",
        "ROBOSANDBOX_AUTH_TOKEN_FILE",
        "ROBOSANDBOX_OUTPUT_DIR",
    }
)


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _format_gpus_flag(gpu: str | int) -> str:
    raw = str(gpu).strip()
    if raw == "all" or raw.startswith("device="):
        return raw
    return f"device={raw}"


def _http_get_json(url: str, timeout_s: float = 2.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), json.loads(body) if body else {}
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            data = {"raw": body}
        return int(err.code), data


@dataclass
class DockerConfig:
    """Declarative launch specification for a stateful simulator Docker image."""

    image: str
    gpu: str | int | None = "0"

    # Optional read-only / writable mounts (omit for self-contained images)
    volumes: Mapping[str | Path, str] = field(default_factory=dict)
    output_dir: str | Path | None = None
    container_output_dir: str = "/tmp/robosandbox-output"

    # Hardened container isolation defaults (aligned with closed-source deployment)
    read_only: bool = True
    shm_size: str = "4g"
    tmpfs_size: str = "1g"
    extra_tmpfs: Mapping[str, str] = field(default_factory=dict)
    user: str | None = "2000:2000"
    drop_all_caps: bool = True
    no_new_privileges: bool = True
    seccomp_profile: str | Path | None = None

    # Networking & authentication
    bind_host: str = "127.0.0.1"
    host_port: int | None = None
    container_port: int = 19100
    network: str | None = None
    auth_token: str | None = field(default=None, repr=False)
    auth_token_file: str | Path | None = None
    container_auth_token_file: str = "/run/secrets/sim_auth_token"

    # Additional container runtime arguments
    env: Mapping[str, str] = field(default_factory=dict)
    env_aliases: Mapping[str, str | Sequence[str]] = field(default_factory=dict)
    extra_args: Sequence[str] = ()
    startup_timeout_s: float = 180.0
    poll_interval_s: float = 0.5
    docker_bin: str = "docker"

    def __post_init__(self) -> None:
        if not self.image or not self.image.strip():
            raise ValueError("DockerConfig.image must be a non-empty Docker image name")
        if self.startup_timeout_s <= 0:
            raise ValueError("startup_timeout_s must be positive")
        if self.container_port <= 0 or self.container_port > 65535:
            raise ValueError(f"invalid container_port: {self.container_port}")
        for canonical_key, target in self.env_aliases.items():
            if canonical_key not in STANDARD_CONTAINER_ENV_KEYS:
                raise ValueError(
                    f"unknown canonical env key {canonical_key!r} in DockerConfig.env_aliases; "
                    f"expected one of {sorted(STANDARD_CONTAINER_ENV_KEYS)}"
                )
            aliases = (target,) if isinstance(target, str) else tuple(target)
            if not aliases or any(not isinstance(a, str) or not a.strip() for a in aliases):
                raise ValueError(
                    f"DockerConfig.env_aliases[{canonical_key!r}] must map to non-empty env var name(s)"
                )

    @classmethod
    def for_wondersim(
        cls,
        image: str,
        *,
        wspkg_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        shared_assets_dir: str | Path | None = None,
        renderer: str = "ovrtx",
        env_cfg_type: str | None = "dual_yam",
        runtime_mode: str = "kitless",
        visualizer: str = "none",
        gpu: str | int | None = "0",
        shm_size: str = "4g",
        tmpfs_size: str = "8g",
        ext_tmpfs_size: str = "2g",
        read_only: bool = True,
        user: str | None = "2000:2000",
        volumes: Mapping[str | Path, str] | None = None,
        env: Mapping[str, str] | None = None,
        extra_tmpfs: Mapping[str, str] | None = None,
        extra_args: Sequence[str] = (),
        **kwargs: Any,
    ) -> DockerConfig:
        """Build a hardened ``DockerConfig`` pre-wired for WonderSim images.

        Handles WonderSim's container contract automatically:
        - Mounts ``wspkg_dir`` to ``/wondersim:ro`` and sets ``WONDERSIM_WSPKG_DIR=/wondersim``;
        - Adds an executable ``/tmp/wondersim-ext`` tmpfs under ``--read-only`` as required by
          WonderSim task packages while keeping ``/tmp`` itself ``noexec``;
        - Uses ``tmpfs_size="8g"`` and ``--renderer ovrtx`` by default (build the ``-ovrtx``
          overlay via ``deploy/Dockerfile.ovrtx`` on top of ``ghcr.io/wondayai/wondersim``;
          ``newton_warp`` is not recommended for standard usage; for ``config_only`` images,
          pass external 3D robot assets via ``volumes``).
        """
        merged_volumes: dict[str | Path, str] = {}
        if wspkg_dir is not None:
            merged_volumes[wspkg_dir] = "/wondersim:ro"
        if cache_dir is not None:
            merged_volumes[cache_dir] = "/tmp/wondersim-cache:rw"
        if shared_assets_dir is not None:
            merged_volumes[shared_assets_dir] = "/wondersim/shared_assets:ro"
        if volumes:
            merged_volumes.update(volumes)

        merged_env: dict[str, str] = {}
        if wspkg_dir is not None:
            merged_env["WONDERSIM_WSPKG_DIR"] = "/wondersim"
        if env:
            merged_env.update({str(k): str(v) for k, v in env.items()})

        merged_tmpfs: dict[str, str] = {}
        if read_only:
            ext_opts = [f"rw,exec,nosuid,nodev,size={ext_tmpfs_size}"]
            if user and ":" in user:
                uid_str, gid_str = user.split(":", 1)
                if uid_str.isdigit() and gid_str.isdigit():
                    ext_opts.append(f"uid={uid_str},gid={gid_str}")
            ext_opts.append("mode=0700")
            merged_tmpfs["/tmp/wondersim-ext"] = ",".join(ext_opts)
        if extra_tmpfs:
            merged_tmpfs.update({str(k): str(v) for k, v in extra_tmpfs.items()})

        merged_args: list[str] = [
            "--runtime-mode",
            runtime_mode,
            "--visualizer",
            visualizer,
            "--renderer",
            renderer,
        ]
        if env_cfg_type is not None:
            merged_args.extend(["--env_cfg_type", env_cfg_type])
        merged_args.extend(str(a) for a in extra_args)

        return cls(
            image=image,
            gpu=gpu,
            volumes=merged_volumes,
            read_only=read_only,
            shm_size=shm_size,
            tmpfs_size=tmpfs_size,
            extra_tmpfs=merged_tmpfs,
            user=user,
            env=merged_env,
            extra_args=merged_args,
            **kwargs,
        )


def build_docker_run_command(
    config: DockerConfig,
    *,
    container_name: str,
    host_port: int,
    env_file: Path,
    sandbox_id: str,
) -> list[str]:
    """Assemble hardened ``docker run -d`` argv (no shell interpolation, no CLI secrets)."""
    cmd: list[str] = [
        config.docker_bin,
        "run",
        "-d",
        "--name",
        container_name,
        "--label",
        "robosandbox.managed=true",
        "--label",
        f"robosandbox.owner_pid={os.getpid()}",
        "--label",
        f"robosandbox.sandbox_id={sandbox_id}",
        "--shm-size",
        config.shm_size,
        "-p",
        f"{config.bind_host}:{host_port}:{config.container_port}",
        "--env-file",
        str(env_file),
    ]

    if config.gpu is not None:
        cmd.extend(["--gpus", _format_gpus_flag(config.gpu)])
    if config.network is not None:
        cmd.extend(["--network", config.network])
    if config.read_only:
        cmd.append("--read-only")
        cmd.extend(["--tmpfs", f"/tmp:rw,noexec,nosuid,size={config.tmpfs_size}"])
    for target_path, opts in config.extra_tmpfs.items():
        cmd.extend(["--tmpfs", f"{target_path}:{opts}"])
    if config.user is not None:
        cmd.extend(["--user", config.user])
    if config.drop_all_caps:
        cmd.extend(["--cap-drop", "ALL"])
    if config.no_new_privileges:
        cmd.extend(["--security-opt", "no-new-privileges:true"])
    if config.seccomp_profile is not None:
        seccomp = Path(config.seccomp_profile).resolve()
        if not seccomp.is_file():
            raise FileNotFoundError(f"seccomp_profile not found: {seccomp}")
        cmd.extend(["--security-opt", f"seccomp={seccomp}"])

    if config.auth_token_file is not None:
        tok_path = Path(config.auth_token_file).resolve()
        if not tok_path.is_file():
            raise FileNotFoundError(f"auth_token_file not found: {tok_path}")
        cmd.extend(["-v", f"{tok_path}:{config.container_auth_token_file}:ro"])

    if config.output_dir is not None:
        out_path = Path(config.output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        cmd.extend(["-v", f"{out_path}:{config.container_output_dir}:rw"])

    for host_src, target in config.volumes.items():
        src = Path(host_src).resolve()
        if not src.exists():
            raise FileNotFoundError(f"mounted host path does not exist: {src}")
        cmd.extend(["-v", f"{src}:{target}"])

    cmd.append(config.image)
    cmd.extend(str(arg) for arg in config.extra_args)
    return cmd


def _write_ephemeral_env_file(env_vars: Mapping[str, str]) -> Path:
    fd, raw_path = tempfile.mkstemp(prefix="robosandbox-env-", suffix=".env")
    path = Path(raw_path)
    try:
        os.chmod(path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for key, value in env_vars.items():
                if "\n" in str(key) or "\n" in str(value):
                    raise ValueError(f"newlines are not allowed in env var {key!r}")
                handle.write(f"{key}={value}\n")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


class DockerSandbox:
    """Control handle to a managed or persistent Docker sandbox."""

    def __init__(
        self,
        *,
        container_id: str,
        container_name: str,
        ws_url: str,
        http_base_url: str,
        auth_token: str,
        docker_bin: str,
    ) -> None:
        self._container_id = container_id
        self._container_name = container_name
        self._ws_url = ws_url
        self._http_base_url = http_base_url
        self._auth_token = auth_token
        self._docker_bin = docker_bin
        self._closed = False
        atexit.register(self.close)

    @property
    def container_id(self) -> str:
        return self._container_id

    @property
    def container_name(self) -> str:
        return self._container_name

    @property
    def ws_url(self) -> str:
        return self._ws_url

    @property
    def http_base_url(self) -> str:
        return self._http_base_url

    @property
    def auth_token(self) -> str:
        """Control-plane bearer token (keep strictly on trainer/examiner side)."""
        return self._auth_token

    def control_rpc_config(
        self, *, request_timeout_s: float = 1200.0, decode_images: bool = True, **kwargs: Any
    ) -> RpcConfig:
        """Return a serializable control-plane :class:`RpcConfig` for trainers or examiners."""
        return RpcConfig(
            url=self._ws_url,
            auth_token=self._auth_token,
            request_timeout_s=request_timeout_s,
            decode_images=decode_images,
            **kwargs,
        )

    def is_running(self) -> bool:
        if self._closed:
            return False
        proc = subprocess.run(
            [self._docker_bin, "inspect", "-f", "{{.State.Running}}", self._container_id],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and proc.stdout.strip().lower() == "true"

    def logs(self, *, tail: int = 100) -> str:
        proc = subprocess.run(
            [self._docker_bin, "logs", "--tail", str(tail), self._container_id],
            capture_output=True,
            text=True,
            check=False,
        )
        return (proc.stdout + proc.stderr).strip()

    def health(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        status, data = _http_get_json(f"{self._http_base_url}/healthz", timeout_s=timeout_s)
        data.setdefault("http_status", status)
        return data

    def connect(
        self,
        *,
        request_timeout_s: float = 1200.0,
        decode_images: bool = True,
        env_cls: type[RpcEnv] = RpcEnv,
        **kwargs: Any,
    ) -> RpcEnv:
        """Open a full-privilege control-plane client (for RL training or examiner).

        ``env_cls`` must accept :class:`RpcConfig`. It defaults to ``RpcEnv`` so
        generic Docker callers keep the existing behavior. Specialized adapters
        can provide a subclass to customize the client-facing API.
        """
        return env_cls(
            self.control_rpc_config(
                request_timeout_s=request_timeout_s,
                decode_images=decode_images,
                **kwargs,
            )
        )

    def connect_async(
        self,
        *,
        request_timeout_s: float = 1200.0,
        decode_images: bool = True,
        async_env_cls: type[AsyncRpcEnv] = AsyncRpcEnv,
        **kwargs: Any,
    ) -> AsyncRpcEnv:
        """Open an async full-privilege control-plane client.

        ``async_env_cls`` must accept :class:`RpcConfig`. It defaults to
        ``AsyncRpcEnv`` so generic Docker callers keep the existing behavior.
        """
        return async_env_cls(
            self.control_rpc_config(
                request_timeout_s=request_timeout_s,
                decode_images=decode_images,
                **kwargs,
            )
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        subprocess.run(
            [self._docker_bin, "rm", "-f", self._container_id],
            capture_output=True,
            text=True,
            check=False,
        )

    def __enter__(self) -> DockerSandbox:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _resolve_auth_token(config: DockerConfig) -> str:
    if config.auth_token is not None:
        return config.auth_token
    if config.auth_token_file is not None:
        token = Path(config.auth_token_file).read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError(f"auth_token_file {config.auth_token_file} is empty")
        return token
    return secrets.token_hex(32)


def _wait_until_ready(
    sandbox: DockerSandbox, *, timeout_s: float, poll_interval_s: float
) -> None:
    deadline = time.monotonic() + timeout_s
    last_detail = "no response from /readyz yet"

    while time.monotonic() < deadline:
        if not sandbox.is_running():
            logs = sandbox.logs(tail=80)
            raise SandboxStartupError(
                f"Docker sandbox {sandbox.container_name!r} exited before becoming ready.\n"
                f"--- container logs ---\n{logs}"
            )
        try:
            h_status, h_data = _http_get_json(f"{sandbox.http_base_url}/healthz", timeout_s=2.0)
            if h_status == 503 and h_data.get("status") == "crashed":
                logs = sandbox.logs(tail=80)
                raise SandboxStartupError(
                    f"Docker sandbox {sandbox.container_name!r} reported crashed: {h_data}\n"
                    f"--- container logs ---\n{logs}"
                )
            r_status, r_data = _http_get_json(f"{sandbox.http_base_url}/readyz", timeout_s=2.0)
            if r_status == 200 and r_data.get("ready", True):
                return
            last_detail = f"HTTP {r_status}: {r_data}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_detail = str(exc)
        time.sleep(poll_interval_s)

    logs = sandbox.logs(tail=80)
    raise SandboxStartupError(
        f"Docker sandbox {sandbox.container_name!r} did not become ready within "
        f"{timeout_s}s ({last_detail}).\n--- container logs ---\n{logs}"
    )


def _verify_auth_enforced(sandbox: DockerSandbox) -> None:
    """Fail startup unless the container rejects a connection without a token.

    Exam isolation rests on the container honoring ``ROBOSANDBOX_AUTH_TOKEN``;
    an image that ignores it would give every connection the control role.
    """
    probe = RpcEnv(
        RpcConfig(
            url=sandbox.ws_url,
            auth_token=None,
            max_connect_attempts=1,
            connect_timeout_s=5.0,
            handshake_timeout_s=5.0,
        )
    )
    try:
        probe.connect()
    except SandboxError as exc:
        if exc.code is ErrorCode.UNAUTHORIZED:
            return
        raise SandboxStartupError(
            f"Docker sandbox {sandbox.container_name!r} failed the auth probe: {exc}"
        ) from exc
    except ConnectionError as exc:
        raise SandboxStartupError(
            f"Docker sandbox {sandbox.container_name!r} is ready but its WebSocket "
            f"endpoint is unreachable: {exc}"
        ) from exc
    finally:
        probe.close()
    raise SandboxStartupError(
        f"Docker sandbox {sandbox.container_name!r} accepted a connection without a token; "
        "the image must enforce ROBOSANDBOX_AUTH_TOKEN / ROBOSANDBOX_AUTH_TOKEN_FILE"
    )


def build_container_env(
    config: DockerConfig, *, auth_token: str
) -> dict[str, str]:
    """Assemble the container environment contract (canonical keys + aliases + user overrides).

    A token read from ``auth_token_file`` reaches the container only through the
    mounted file, so ``docker inspect`` does not show it.
    """
    env_vars: dict[str, str] = {
        "ROBOSANDBOX_HOST": "0.0.0.0",
        "ROBOSANDBOX_PORT": str(config.container_port),
        "ROBOSANDBOX_REQUIRE_AUTH": "1",
    }
    if config.auth_token_file is not None:
        env_vars["ROBOSANDBOX_AUTH_TOKEN_FILE"] = config.container_auth_token_file
    else:
        env_vars["ROBOSANDBOX_AUTH_TOKEN"] = auth_token
    if config.output_dir is not None:
        env_vars["ROBOSANDBOX_OUTPUT_DIR"] = config.container_output_dir

    for canonical_key, target in config.env_aliases.items():
        if canonical_key not in env_vars:
            continue
        aliases = (target,) if isinstance(target, str) else tuple(target)
        for alias in aliases:
            env_vars[alias] = env_vars[canonical_key]

    env_vars.update({str(k): str(v) for k, v in config.env.items()})
    return env_vars


def start_docker(config: DockerConfig) -> DockerSandbox:
    """Start a persistent Docker sandbox, wait for ``/readyz``, and return its handle."""
    sandbox_id = uuid4().hex[:12]
    container_name = f"robosandbox-{sandbox_id}"
    host_port = (
        config.host_port
        if config.host_port is not None
        else _find_free_port(config.bind_host)
    )
    auth_token = _resolve_auth_token(config)
    env_vars = build_container_env(config, auth_token=auth_token)

    env_file = _write_ephemeral_env_file(env_vars)
    try:
        cmd = build_docker_run_command(
            config,
            container_name=container_name,
            host_port=host_port,
            env_file=env_file,
            sandbox_id=sandbox_id,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        # Docker daemon reads --env-file synchronously during `docker run -d`.
        env_file.unlink(missing_ok=True)

    if proc.returncode != 0:
        raise SandboxStartupError(
            f"docker run failed (exit {proc.returncode}) for image {config.image!r}:\n"
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )

    container_id = proc.stdout.strip().splitlines()[-1].strip()
    sandbox = DockerSandbox(
        container_id=container_id,
        container_name=container_name,
        ws_url=f"ws://{config.bind_host}:{host_port}",
        http_base_url=f"http://{config.bind_host}:{host_port}",
        auth_token=auth_token,
        docker_bin=config.docker_bin,
    )
    try:
        _wait_until_ready(
            sandbox,
            timeout_s=config.startup_timeout_s,
            poll_interval_s=config.poll_interval_s,
        )
        _verify_auth_enforced(sandbox)
    except BaseException:
        sandbox.close()
        raise
    return sandbox


@contextmanager
def open_docker(
    config: DockerConfig,
    *,
    request_timeout_s: float = 1200.0,
    decode_images: bool = True,
    env_cls: type[RpcEnv] = RpcEnv,
    **rpc_kwargs: Any,
) -> Iterator[RpcEnv]:
    """Managed single-line context manager: start Docker -> connect -> yield SandboxEnv -> cleanup."""
    sandbox = start_docker(config)
    try:
        with sandbox.connect(
            request_timeout_s=request_timeout_s,
            decode_images=decode_images,
            env_cls=env_cls,
            **rpc_kwargs,
        ) as env:
            yield env
    finally:
        sandbox.close()


@asynccontextmanager
async def open_docker_async(
    config: DockerConfig,
    *,
    request_timeout_s: float = 1200.0,
    decode_images: bool = True,
    async_env_cls: type[AsyncRpcEnv] = AsyncRpcEnv,
    **rpc_kwargs: Any,
) -> AsyncIterator[AsyncRpcEnv]:
    """Async managed context manager: start Docker -> connect AsyncRpcEnv -> cleanup."""
    sandbox = await asyncio.to_thread(start_docker, config)
    try:
        async with sandbox.connect_async(
            request_timeout_s=request_timeout_s,
            decode_images=decode_images,
            async_env_cls=async_env_cls,
            **rpc_kwargs,
        ) as env:
            yield env
    finally:
        await asyncio.to_thread(sandbox.close)


__all__ = [
    "DockerConfig",
    "DockerSandbox",
    "STANDARD_CONTAINER_ENV_KEYS",
    "build_container_env",
    "build_docker_run_command",
    "open_docker",
    "open_docker_async",
    "start_docker",
]
