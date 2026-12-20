"""Select an environment for inference, training and replay.

``source`` runs the in-memory example. ``robodojo`` and ``robotwin`` select
local simulator adapters. ``rpc`` connects to a running service and ``docker``
manages a container.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from robosandbox_api import SandboxEnv


def add_provider_args(parser: argparse.ArgumentParser) -> None:
    """Register unified provider CLI arguments shared across Infer & RL demos."""
    group = parser.add_argument_group("Environment provider (RoboSandbox_API)")
    group.add_argument(
        "--provider",
        choices=("source", "robodojo", "robotwin", "rpc", "docker"),
        default="source",
        help="Environment to use (default: source)",
    )
    group.add_argument("--url", type=str, default=None, help="RPC ws:// URL (for --provider rpc)")
    group.add_argument(
        "--urls",
        type=str,
        default=None,
        help="Comma-separated multi-Pod RPC ws:// URLs (for multi-GPU StatefulSet RL pools)",
    )
    group.add_argument(
        "--statefulset-name",
        type=str,
        default=None,
        help="Optional K8s StatefulSet name used with --headless-service & --replicas",
    )
    group.add_argument(
        "--headless-service",
        type=str,
        default="wondersim-headless",
        help="K8s Headless Service name (default: wondersim-headless)",
    )
    group.add_argument("--k8s-namespace", type=str, default=None, help="Optional K8s namespace")
    group.add_argument("--replicas", type=int, default=1, help="StatefulSet replica count")
    group.add_argument("--rpc-port", type=int, default=19100, help="StatefulSet WS port")
    group.add_argument("--token", type=str, default=None, help="Service credential (prefer --token-file)")
    group.add_argument("--token-file", type=Path, default=None, help="Service credential file")
    group.add_argument("--image", type=str, default=None, help="Docker image (for --provider docker)")
    group.add_argument(
        "--wspkg-dir",
        "--packages-dir",
        dest="wspkg_dir",
        type=Path,
        default=None,
        help="Host *.wspkg directory mounted to /wondersim:ro (for --provider docker)",
    )
    group.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional host shader/Warp cache dir mounted to /tmp/wondersim-cache:rw (for --provider docker)",
    )
    group.add_argument(
        "--docker-renderer",
        type=str,
        default="ovrtx",
        help="WonderSim renderer (default: ovrtx). Use an OVRTX-enabled image.",
    )
    group.add_argument(
        "--docker-volume",
        action="append",
        default=[],
        help="Extra Docker volume HOST:CONTAINER[:ro|rw] (repeatable, for --provider docker)",
    )
    group.add_argument(
        "--docker-arg",
        action="append",
        default=[],
        help="Extra argument appended to container entrypoint (repeatable, for --provider docker)",
    )
    group.add_argument("--gpu", type=str, default="0", help="GPU id for docker/robodojo")
    group.add_argument("--assets-root", type=Path, default=None, help="RoboDojo Assets directory")
    group.add_argument("--task-config", type=str, default="demo_clean", help="RoboTwin task_config")
    group.add_argument("--task", type=str, default=None, help="Task name (auto-picked if omitted)")
    group.add_argument(
        "--env-cfg-type",
        type=str,
        default=None,
        help="Robot env_cfg_type (auto-discovered from capabilities() if omitted; e.g. dual_yam, pi_x5_mobile, tianji_wujihand2)",
    )
    group.add_argument(
        "--image-encoding",
        choices=("raw", "jpeg"),
        default="jpeg",
        help="Camera transport encoding",
    )
    group.add_argument("--max-steps", type=int, default=20, help="Environment max steps per episode")


def resolve_auth_token(args: argparse.Namespace) -> str | None:
    if getattr(args, "token", None):
        return str(args.token).strip()
    token_file = getattr(args, "token_file", None)
    if token_file is not None:
        return Path(token_file).read_text(encoding="utf-8").strip()
    return None


def resolve_rpc_urls(args: argparse.Namespace) -> list[str]:
    """Resolve one or more RPC WebSocket URLs from --urls, --statefulset-name, or --url."""
    raw_urls = getattr(args, "urls", None)
    if raw_urls:
        parsed = [u.strip() for u in str(raw_urls).split(",") if u.strip()]
        if parsed:
            return parsed
    sts_name = getattr(args, "statefulset_name", None)
    if sts_name and str(sts_name).strip():
        from robosandbox_api.base_env.rpc import statefulset_pod_urls

        return statefulset_pod_urls(
            str(sts_name).strip(),
            str(getattr(args, "headless_service", "wondersim-headless")),
            int(getattr(args, "replicas", 1)),
            namespace=getattr(args, "k8s_namespace", None),
            port=int(getattr(args, "rpc_port", 19100)),
        )
    single = getattr(args, "url", None)
    if single and str(single).strip():
        return [str(single).strip()]
    return []


def resolve_default_env_cfg_type(
    env: SandboxEnv, requested: str | None, *, fallback: str = "dual_yam"
) -> str:
    """Resolve robot env_cfg_type from CLI override or server capabilities()."""
    if requested and str(requested).strip():
        return str(requested).strip()
    try:
        caps = env.capabilities()
    except Exception:
        caps = {}
    default_cfg = caps.get("default_env_cfg_type")
    if isinstance(default_cfg, str) and default_cfg.strip():
        return default_cfg.strip()
    avail = caps.get("available_env_cfgs")
    if isinstance(avail, list) and avail:
        return str(avail[0])
    return fallback


def resolve_default_task(env: SandboxEnv, requested: str | None) -> str:
    if requested:
        return requested
    caps = env.capabilities()
    task_ids = caps.get("task_ids") or []
    if not task_ids:
        raise RuntimeError("Environment capabilities() reported no task_ids; pass --task explicitly.")
    return str(task_ids[0])


@contextmanager
def open_env_from_args(args: argparse.Namespace) -> Iterator[SandboxEnv]:
    """Open the selected environment and release it on exit."""
    provider = args.provider
    token = resolve_auth_token(args)

    if provider == "source":
        from demos.provider.mock_robot import DemoSourceRobotEnv

        with DemoSourceRobotEnv() as env:
            yield env
        return

    if provider == "robodojo":
        from adapters.robodojo import RoboDojoEnv

        gpu_id = int(str(args.gpu).split(",")[0]) if str(args.gpu).isdigit() else 0
        with RoboDojoEnv(
            assets_root=args.assets_root,
            default_env_cfg_type=args.env_cfg_type,
            headless=True,
            device_id=gpu_id,
        ) as env:
            yield env
        return

    if provider == "robotwin":
        from adapters.robotwin import RoboTwinEnv

        with RoboTwinEnv(task_config=args.task_config) as env:
            yield env
        return

    if provider == "rpc":
        urls = resolve_rpc_urls(args)
        if not urls:
            raise ValueError("--provider rpc requires --url ws://..., --urls ..., or --statefulset-name ...")
        from adapters.wondersim import WonderSimRpcEnv
        from robosandbox_api import connect_rpc

        with connect_rpc(
            urls[0],
            auth_token=token,
            request_timeout_s=1200.0,
            env_cls=WonderSimRpcEnv,
        ) as env:
            yield env
        return

    if provider == "docker":
        if not args.image:
            raise ValueError("--provider docker requires --image <docker_image>")
        from robosandbox_api import DockerConfig, open_docker

        extra_vols: dict[str | Path, str] = {}
        for spec in getattr(args, "docker_volume", None) or ():
            parts = str(spec).split(":", 1)
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(
                    f"Invalid --docker-volume {spec!r}; expected HOST_PATH:CONTAINER_PATH[:ro|rw]"
                )
            extra_vols[parts[0]] = parts[1]

        wspkg_dir = getattr(args, "wspkg_dir", None)
        cache_dir = getattr(args, "cache_dir", None)
        extra_args = list(getattr(args, "docker_arg", None) or ())
        gpu = None if str(args.gpu).lower() == "none" else args.gpu

        is_wondersim = (
            wspkg_dir is not None
            or cache_dir is not None
            or "wondersim" in str(args.image).lower()
        )
        if is_wondersim:
            renderer = getattr(args, "docker_renderer", "ovrtx")
            cfg = DockerConfig.for_wondersim(
                image=args.image,
                wspkg_dir=wspkg_dir,
                cache_dir=cache_dir,
                renderer=renderer,
                tmpfs_size="8g",
                env_cfg_type=args.env_cfg_type or "dual_yam",
                gpu=gpu,
                auth_token=token,
                volumes=extra_vols,
                extra_args=extra_args,
            )
        else:
            cfg = DockerConfig(
                image=args.image,
                gpu=gpu,
                auth_token=token,
                volumes=extra_vols,
                extra_args=extra_args,
            )
        docker_kwargs = {}
        if is_wondersim:
            from adapters.wondersim import WonderSimRpcEnv

            docker_kwargs["env_cls"] = WonderSimRpcEnv
        with open_docker(cfg, **docker_kwargs) as env:
            yield env
        return

    raise ValueError(f"Unsupported provider: {provider!r}")
