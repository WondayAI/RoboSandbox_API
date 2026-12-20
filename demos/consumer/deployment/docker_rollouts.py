"""Run a simulator image managed by open_docker or reuse it with start_docker.

Preview the Docker command without launching a container with
``python demos/consumer/deployment/docker_rollouts.py --dry-run``.
For a live run, pass ``--image`` and select a task supporting two slots.
Use an OVRTX-enabled WonderSim image with ``--renderer ovrtx`` (the default).
Use ``--wspkg-dir`` for WonderSim task packages and ``--cache-dir`` for caches.
For config_only images, point ``--robots-dir`` at the host Robots directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly from repo checkout without installing.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from demos.common.docker_launch import (
    add_docker_args,
    build_wondersim_config,
    preview_command,
)
from demos.common.episode_loops import (
    hold_all,
    run_closed_book_eval,
    run_rl_rollout,
)
from robosandbox_api import (
    DockerConfig,
    open_docker,
    start_docker,
)


def _print_dry_run(cfg: DockerConfig, *, show_examples: bool) -> None:
    print("=== Docker launch preview ===\n")
    if show_examples:
        print("1) WonderSim (add --wspkg-dir for tasks and --robots-dir for config_only images)")
    print("  ", preview_command(cfg))
    if not show_examples:
        return

    # Example B: Self-contained simulator image.
    open_cfg = DockerConfig(
        image="simulator:example",
        gpu="0",
        read_only=False,
        user=None,
    )
    print("\n2) Self-contained image (no external volume mounts required):")
    print("  ", preview_command(open_cfg))


def _resolve_task_name(env: object, requested: str | None) -> str:
    if requested:
        return requested
    caps = env.capabilities()  # type: ignore[attr-defined]
    task_ids = caps.get("task_ids") or []
    if not task_ids:
        raise RuntimeError("Environment capabilities() reported no task_ids; pass --task explicitly.")
    preferred = "manual_88f3f176_8bf3_4c28_8dca_786b9fa5e170"
    return preferred if preferred in task_ids else str(task_ids[0])


def _build_config_from_args(args: argparse.Namespace, *, wondersim: bool) -> DockerConfig:
    options = {
        "output_dir": args.output_dir,
        "read_only": not args.no_read_only,
        "user": None if args.no_user else args.user,
        "shm_size": args.shm_size,
        "extra_args": args.extra_args,
    }
    if wondersim:
        return build_wondersim_config(args, env_cfg_type=args.env_cfg_type, **options)
    return DockerConfig(
        image=args.image,
        gpu=None if args.gpu.lower() == "none" else args.gpu,
        startup_timeout_s=args.startup_timeout,
        **options,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview or run a simulator container with RoboSandbox_API")
    parser.add_argument("--dry-run", action="store_true", help="Preview the launch command or show examples without --image")
    parser.add_argument("--image", type=str, default=None, help="Stateful simulator Docker image name")
    add_docker_args(parser)
    parser.add_argument("--output-dir", type=str, default=None, help="Host output dir for recorded videos")
    parser.add_argument("--no-read-only", action="store_true", help="Disable --read-only root filesystem")
    parser.add_argument("--no-user", action="store_true", help="Use image default user instead of --user")
    parser.add_argument("--user", type=str, default="2000:2000", help="Container UID:GID")
    parser.add_argument("--shm-size", type=str, default="4g", help="Container /dev/shm tmpfs size")
    parser.add_argument("--task", type=str, default=None, help="Task name (auto-picked from capabilities if omitted)")
    parser.add_argument("--env-cfg-type", help="Robot configuration (WonderSim default: pi_x5_mobile, otherwise dual_yam)")
    parser.add_argument("--persistent", action="store_true", help="Reuse one container for control and exam connections")
    parser.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[], help="Extra args appended to container")
    args = parser.parse_args()

    show_examples = args.dry_run and not args.image
    if show_examples:
        args.image = "<your-registry>/wondersim:<version>-ovrtx"
    elif not args.image:
        parser.error("provide --image <docker_image> to launch a real sandbox, or --dry-run to preview commands")

    wondersim = bool(
        args.wspkg_dir or args.cache_dir or args.shared_assets or args.robots_dir or "wondersim" in args.image.lower()
    )
    if args.env_cfg_type is None:
        args.env_cfg_type = "pi_x5_mobile" if wondersim else "dual_yam"
    cfg = _build_config_from_args(args, wondersim=wondersim)
    if args.dry_run:
        if args.output_dir and not Path(args.output_dir).is_dir():
            parser.error("--dry-run needs an existing --output-dir to preview its mount")
        _print_dry_run(cfg, show_examples=show_examples)
        return

    print(f"=== Docker sandbox (image={cfg.image}) ===")

    env_cls = None
    if wondersim:
        from adapters.wondersim import WonderSimRpcEnv

        env_cls = WonderSimRpcEnv

    if not args.persistent:
        # 1) Managed single-line mode: auto-start container, connect, auto-remove on exit.
        docker_kwargs = {} if env_cls is None else {"env_cls": env_cls}
        with open_docker(cfg, **docker_kwargs) as env:
            task_name = _resolve_task_name(env, args.task)
            run_rl_rollout(
                env,
                tasks=task_name,
                env_cfg_type=args.env_cfg_type,
                num_envs=2,
                image_encoding="jpeg",
                max_steps=4,
            )
            run_closed_book_eval(
                env,
                task_name=task_name,
                env_cfg_type=args.env_cfg_type,
                num_envs=2,
                image_encoding="jpeg",
                max_steps=3,
            )
        return

    # 2) Persistent reusable mode: start once, share across examiner + restricted examinee.
    sandbox = start_docker(cfg)
    try:
        print(f"[Docker] running container={sandbox.container_name} ws_url={sandbox.ws_url}")
        from robosandbox_api.access import exam_view, issue_token
        connect_kwargs = {} if env_cls is None else {"env_cls": env_cls}
        with sandbox.connect(**connect_kwargs) as examiner:
            task_name = _resolve_task_name(examiner, args.task)
            examiner.create_session(
                tasks=task_name,
                env_cfg_type=args.env_cfg_type,
                num_envs=2,
                image_encoding="jpeg",
                max_steps=2,
                force=True,
            )
            examiner.reset(seeds=[1000, 1001])
            with exam_view(auth=issue_token(examiner)) as examinee:
                res = examinee.take_action(hold_all(examinee, examinee.get_obs()))
                assert "rewards" not in res and not hasattr(examinee, "finish")

            report = examiner.finish()
            print(f"[Docker] examiner official report: {report.get('summary')}")
            examiner.close_session()
    finally:
        sandbox.close()
        print("[Docker] container stopped and removed")


if __name__ == "__main__":
    main()
