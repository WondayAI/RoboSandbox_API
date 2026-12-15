"""Docker options shared by the WonderSim quick start and the rollout demo."""

import shlex
from pathlib import Path

from robosandbox_api import DockerConfig
from robosandbox_api.base_env.docker import build_docker_run_command


def add_docker_args(group):
    group.add_argument("--gpu", default="0", help="GPU id, 'all' or 'none' (default: 0)")
    group.add_argument("--wspkg-dir", "--packages-dir", help="Directory containing the .wspkg task packages")
    group.add_argument("--robots-dir", help="External Robots directory for config_only images")
    group.add_argument("--shared-assets", help="Additional assets mounted at /wondersim/shared_assets:ro")
    group.add_argument("--cache-dir", help="Writable local directory for shader and Warp caches")
    group.add_argument("--renderer", default="ovrtx", help="WonderSim renderer (default: ovrtx). Use an OVRTX-enabled image.")
    group.add_argument("--startup-timeout", type=float, default=180.0, help="Seconds to wait for /readyz")


def build_wondersim_config(args, *, env_cfg_type, **options) -> DockerConfig:
    volumes = {}
    if args.robots_dir:
        volumes[args.robots_dir] = "/opt/wondersim/builtin_shared_assets/Robots:ro"
    return DockerConfig.for_wondersim(
        image=args.image,
        env_cfg_type=env_cfg_type,
        gpu=None if args.gpu.lower() == "none" else args.gpu,
        wspkg_dir=args.wspkg_dir,
        shared_assets_dir=args.shared_assets,
        cache_dir=args.cache_dir,
        volumes=volumes,
        renderer=args.renderer,
        tmpfs_size="8g",
        startup_timeout_s=args.startup_timeout,
        **options,
    )


def preview_command(config: DockerConfig) -> str:
    """Show the real Docker arguments with placeholders for per-launch values."""
    command = build_docker_run_command(
        config,
        container_name="robosandbox-demo",
        host_port=19100,
        env_file=Path("/tmp/robosandbox-env-ephemeral.env"),
        sandbox_id="demo",
    )
    return shlex.join(command)
