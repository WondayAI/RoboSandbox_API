"""Tests for Peer Provider 3 (Docker Sandbox) CLI assembly, lifecycle, and isolation."""

from __future__ import annotations

import json
import stat
import sys
import textwrap
from pathlib import Path

import pytest
from robosandbox_api import connect_rpc
from robosandbox_api.access import issue_token, revoke_token, exam_view

from robosandbox_api import (
    STANDARD_CONTAINER_ENV_KEYS,
    DockerConfig,
    ErrorCode,
    RpcEnv,
    SandboxError,
    SandboxStartupError,
    build_container_env,
    open_docker,
    start_docker,
)
from robosandbox_api.base_env.docker import build_docker_run_command


def test_build_docker_run_command_hardened_and_self_contained(tmp_path: Path) -> None:
    assets_dir = tmp_path / "shared_assets"
    pkgs_dir = tmp_path / "pkgs"
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    seccomp = tmp_path / "seccomp.json"
    env_file = tmp_path / "secret.env"
    for d in (assets_dir, pkgs_dir, cache_dir):
        d.mkdir()
    seccomp.write_text("{}", encoding="utf-8")
    env_file.write_text("ROBOSANDBOX_AUTH_TOKEN=xyz\n", encoding="utf-8")

    # 1) Hardened closed-source base image + external mounts (WonderSim style)
    cfg = DockerConfig(
        image="wondersim:1.0.0",
        gpu="0",
        volumes={
            assets_dir: "/wondersim/shared_assets:ro",
            pkgs_dir: "/mnt/packages:ro",
            cache_dir: "/tmp/wondersim-cache:rw",
        },
        output_dir=out_dir,
        seccomp_profile=seccomp,
        extra_args=["--runtime-mode", "kitless", "--renderer", "ovrtx"],
    )
    cmd = build_docker_run_command(
        cfg,
        container_name="robosandbox-test",
        host_port=19999,
        env_file=env_file,
        sandbox_id="test",
    )
    assert "--read-only" in cmd
    assert "--cap-drop" in cmd and "ALL" in cmd
    assert "--security-opt" in cmd and "no-new-privileges:true" in cmd
    assert f"seccomp={seccomp}" in cmd
    assert "--user" in cmd and "2000:2000" in cmd
    assert "--shm-size" in cmd and "4g" in cmd
    assert "--gpus" in cmd and "device=0" in cmd
    assert "127.0.0.1:19999:19100" in cmd
    assert "--env-file" in cmd and str(env_file) in cmd
    # Secrets must NEVER appear inline on CLI argv.
    assert "-e" not in cmd
    assert cmd[-5:] == ["wondersim:1.0.0", "--runtime-mode", "kitless", "--renderer", "ovrtx"]

    # 2) Self-contained open-source image (relaxed rootfs/user, CPU-only)
    open_cfg = DockerConfig(
        image="robotwin-env:2.0",
        gpu=None,
        read_only=False,
        user=None,
    )
    open_cmd = build_docker_run_command(
        open_cfg,
        container_name="robosandbox-open",
        host_port=19998,
        env_file=env_file,
        sandbox_id="open",
    )
    assert "--read-only" not in open_cmd
    assert "--user" not in open_cmd
    assert "--gpus" not in open_cmd
    assert open_cmd[-1] == "robotwin-env:2.0"


def _create_fake_docker_cli(
    tmp_path: Path, *, crash_immediately: bool = False, ignore_auth: bool = False
) -> tuple[Path, Path]:
    """Create an executable fake `docker` binary that spawns a real RpcEnvServer.

    ``ignore_auth`` models an image that does not honor the token contract.
    """
    state_dir = tmp_path / "fake_docker_state"
    state_dir.mkdir()
    script = tmp_path / "docker"
    repo_root = Path(__file__).resolve().parents[2]

    body = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json, os, signal, subprocess, sys, time
        from pathlib import Path

        STATE_DIR = Path({str(state_dir)!r})
        REPO_ROOT = Path({str(repo_root)!r})
        CRASH = {crash_immediately!r}
        IGNORE_AUTH = {ignore_auth!r}

        args = sys.argv[1:]
        sub = args[0]

        if sub == "run":
            env_file = None
            port_map = None
            name = "container"
            mounts = {{}}
            i = 1
            while i < len(args):
                if args[i] == "--env-file":
                    env_file = Path(args[i + 1]); i += 2
                elif args[i] == "-v":
                    host_path, container_path = args[i + 1].split(":")[:2]
                    mounts[container_path] = host_path; i += 2
                elif args[i] == "-p":
                    port_map = args[i + 1]; i += 2
                elif args[i] == "--name":
                    name = args[i + 1]; i += 2
                else:
                    i += 1

            # Verify env file permissions are 0600 and capture it for assertions.
            mode = env_file.stat().st_mode & 0o777
            (STATE_DIR / "env_file_path.txt").write_text(str(env_file))
            (STATE_DIR / "env_file_mode.txt").write_text(oct(mode))
            parsed_env = {{}}
            for line in env_file.read_text().splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    parsed_env[k] = v
            (STATE_DIR / "env_keys.json").write_text(json.dumps(sorted(parsed_env)))
            token_file = parsed_env.get("ROBOSANDBOX_AUTH_TOKEN_FILE")
            if token_file is not None:
                parsed_env["ROBOSANDBOX_AUTH_TOKEN_FILE"] = mounts[token_file]
            if IGNORE_AUTH:
                for key in ("ROBOSANDBOX_AUTH_TOKEN", "ROBOSANDBOX_AUTH_TOKEN_FILE"):
                    parsed_env.pop(key, None)
                parsed_env["ROBOSANDBOX_REQUIRE_AUTH"] = "0"

            host, host_port, _container_port = port_map.split(":")
            log_file = STATE_DIR / f"{{name}}.log"

            if CRASH:
                log_file.write_text("FATAL: simulated missing GPU driver\\n")
                (STATE_DIR / f"{{name}}.json").write_text(json.dumps({{"pid": None, "running": False}}))
                print(name)
                sys.exit(0)

            server_code = '''
        import os, sys
        sys.path.insert(0, os.environ["TEST_REPO_ROOT"])
        sys.path.insert(0, os.environ["TEST_REPO_ROOT"] + "/src")
        from robosandbox_api.base_env.rpc import RpcEnvServer, ServerConfig, resolve_server_auth_token
        from tests.fake_env import FakeRobotEnv

        server = RpcEnvServer(
            FakeRobotEnv(),
            ServerConfig(
                host=os.environ["BIND_HOST"],
                port=int(os.environ["BIND_PORT"]),
                auth_token=resolve_server_auth_token(
                    host=os.environ["BIND_HOST"],
                    auth_token=os.environ.get("ROBOSANDBOX_AUTH_TOKEN"),
                    auth_token_file=os.environ.get("ROBOSANDBOX_AUTH_TOKEN_FILE"),
                    require_auth=os.environ.get("ROBOSANDBOX_REQUIRE_AUTH") == "1",
                ),
            ),
        )
        server.serve_forever_main_thread(install_signal_handlers=True)
        '''
            child_env = os.environ.copy()
            child_env.update(parsed_env)
            child_env["TEST_REPO_ROOT"] = str(REPO_ROOT)
            child_env["BIND_HOST"] = host
            child_env["BIND_PORT"] = host_port
            with open(log_file, "wb") as lf:
                proc = subprocess.Popen(
                    [sys.executable, "-c", server_code],
                    env=child_env,
                    stdout=lf,
                    stderr=lf,
                    start_new_session=True,
                )
            (STATE_DIR / f"{{name}}.json").write_text(json.dumps({{"pid": proc.pid, "running": True}}))
            print(name)
            sys.exit(0)

        if sub == "inspect":
            cid = args[-1]
            meta = json.loads((STATE_DIR / f"{{cid}}.json").read_text())
            pid = meta.get("pid")
            alive = False
            if pid:
                try:
                    os.kill(pid, 0)
                    alive = True
                except OSError:
                    alive = False
            print("true" if alive else "false")
            sys.exit(0)

        if sub == "logs":
            cid = args[-1]
            log_file = STATE_DIR / f"{{cid}}.log"
            if log_file.exists():
                sys.stdout.write(log_file.read_text())
            sys.exit(0)

        if sub == "rm":
            cid = args[-1]
            meta_file = STATE_DIR / f"{{cid}}.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text())
                pid = meta.get("pid")
                if pid:
                    try:
                        os.killpg(pid, signal.SIGTERM)
                    except OSError:
                        pass
                meta_file.unlink(missing_ok=True)
            (STATE_DIR / f"{{cid}}.removed").write_text("1")
            sys.exit(0)
        """
    )
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, state_dir


def test_docker_sandbox_managed_and_persistent_with_exam_isolation(tmp_path: Path) -> None:
    fake_docker, state_dir = _create_fake_docker_cli(tmp_path)

    # 1) Managed single-line mode: open_docker() auto-starts & auto-removes container.
    cfg = DockerConfig(
        image="fake-stateful-sim:1.0",
        gpu=None,
        read_only=False,
        user=None,
        docker_bin=str(fake_docker),
        startup_timeout_s=15.0,
        poll_interval_s=0.1,
    )
    with open_docker(cfg) as env:
        # Ephemeral --env-file was 0600 and deleted right after `docker run -d`!
        env_file_path = Path((state_dir / "env_file_path.txt").read_text().strip())
        assert (state_dir / "env_file_mode.txt").read_text().strip() == "0o600"
        assert not env_file_path.exists()

        env.create_session(tasks="align_blocks", num_envs=2, terminate_on_success=True, max_steps=2)
        env.reset(seeds=[1, 2])
        assert len(env.get_obs()["observations"]) == 2
        res = env.take_action([{"a": 1}, {"a": 1}])
        assert res == {"step_counts": [1, 1], "dones": [False, False], "executed": [True, True]}

    removed_markers = list(state_dir.glob("*.removed"))
    assert len(removed_markers) == 1

    # A persistent container supports independent, revocable episode credentials.
    exam_cfg = DockerConfig(
        image="fake-stateful-sim:1.0",
        gpu=None,
        read_only=False,
        user=None,
        docker_bin=str(fake_docker),
        startup_timeout_s=15.0,
        poll_interval_s=0.1,
    )
    sandbox = start_docker(exam_cfg)
    assert sandbox.is_running() is True
    assert sandbox.health()["ok"] is True
    assert isinstance(sandbox.auth_token, str) and len(sandbox.auth_token) >= 16
    ctrl_cfg = sandbox.control_rpc_config(request_timeout_s=30.0)
    assert ctrl_cfg.url == sandbox.ws_url and ctrl_cfg.auth_token == sandbox.auth_token
    try:
        with RpcEnv(ctrl_cfg) as direct_ctrl:
            assert direct_ctrl.health()["ok"] is True
        with sandbox.connect() as examiner:
            examiner.create_session(tasks="align_blocks", num_envs=1, max_steps=2)
            examiner.reset(seeds=[5])
            auth = issue_token(examiner)
            assert auth.token != sandbox.auth_token
            with exam_view(auth=auth) as candidate:
                step_res = candidate.take_action([{"a": 1}])
                assert "rewards" not in step_res
                assert "reward_breakdown" not in step_res
                assert not hasattr(candidate, "finish")
                revoke_token(examiner, auth.grant_id)
                with pytest.raises(SandboxError) as exc:
                    candidate.get_obs()
                assert exc.value.code is ErrorCode.UNAUTHORIZED
            with exam_view(env=examiner) as local:
                assert local.step_counts == [1]
            fin = examiner.finish()
            assert fin["step_counts"] == [1]
    finally:
        sandbox.close()
    assert sandbox.is_running() is False


def _fake_cfg(fake_docker: Path, **overrides: object) -> DockerConfig:
    return DockerConfig(
        image="fake-stateful-sim:1.0",
        gpu=None,
        read_only=False,
        user=None,
        docker_bin=str(fake_docker),
        startup_timeout_s=15.0,
        poll_interval_s=0.1,
        **overrides,
    )


def test_docker_exam_client_is_server_enforced_by_default(tmp_path: Path) -> None:
    fake_docker, state_dir = _create_fake_docker_cli(tmp_path)
    token_file = tmp_path / "ctrl.token"
    token_file.write_text("file-control-token-0123456789\n", encoding="utf-8")
    with start_docker(_fake_cfg(fake_docker, auth_token_file=token_file)) as sandbox:
        # The control token reaches the container only through the mounted file.
        env_keys = json.loads((state_dir / "env_keys.json").read_text())
        assert "ROBOSANDBOX_AUTH_TOKEN" not in env_keys
        assert "ROBOSANDBOX_AUTH_TOKEN_FILE" in env_keys
        assert sandbox.auth_token == "file-control-token-0123456789"
        with sandbox.connect() as examiner:
            examiner.create_session(tasks="align_blocks")
            examiner.reset(seeds=[3])
            auth = issue_token(examiner)
            with exam_view(auth=auth) as candidate:
                res = candidate.take_action([{"a": 1}])
                assert "rewards" not in res and "terminated" not in res
            with pytest.raises(SandboxError) as exc:
                with connect_rpc(sandbox.ws_url, auth_token=auth.token):
                    pytest.fail("an episode credential cannot grant control")
            assert exc.value.code is ErrorCode.UNAUTHORIZED


def test_docker_startup_rejects_image_that_ignores_auth(tmp_path: Path) -> None:
    fake_docker, state_dir = _create_fake_docker_cli(tmp_path, ignore_auth=True)
    with pytest.raises(SandboxStartupError, match="accepted a connection without a token"):
        start_docker(_fake_cfg(fake_docker))
    assert len(list(state_dir.glob("*.removed"))) == 1


def test_docker_sandbox_fails_fast_with_logs_when_container_crashes(tmp_path: Path) -> None:
    fake_docker, state_dir = _create_fake_docker_cli(tmp_path, crash_immediately=True)
    cfg = DockerConfig(
        image="broken-sim:1.0",
        gpu=None,
        read_only=False,
        user=None,
        docker_bin=str(fake_docker),
        startup_timeout_s=10.0,
        poll_interval_s=0.05,
    )
    with pytest.raises(SandboxStartupError) as exc_info:
        start_docker(cfg)
    assert "FATAL: simulated missing GPU driver" in str(exc_info.value)
    # Failed container must be cleaned up automatically.
    assert len(list(state_dir.glob("*.removed"))) == 1


def test_build_container_env_contract_aliases_and_extra_tmpfs(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    env_file = tmp_path / "secret.env"
    env_file.write_text("ROBOSANDBOX_AUTH_TOKEN=xyz\n", encoding="utf-8")

    cfg = DockerConfig(
        image="generic-sim-sandbox:1.0",
        gpu=None,
        output_dir=out_dir,
        container_port=19200,
        extra_tmpfs={"/tmp/sandbox-ext": "rw,exec,nosuid,nodev,size=2g"},
        env_aliases={
            "ROBOSANDBOX_HOST": "SIM_HOST",
            "ROBOSANDBOX_PORT": ("SIM_PORT", "SIM_API_PORT"),
            "ROBOSANDBOX_REQUIRE_AUTH": "SIM_REQUIRE_AUTH",
            "ROBOSANDBOX_AUTH_TOKEN": "SIM_AUTH_TOKEN",
            "ROBOSANDBOX_OUTPUT_DIR": "SIM_OUTPUT_DIR",
        },
        env={"CUSTOM_FLAG": "1", "SIM_HOST": "127.0.0.1"},
    )
    env_vars = build_container_env(cfg, auth_token="ctrl-tok-999")
    assert env_vars["ROBOSANDBOX_HOST"] == "0.0.0.0"
    assert env_vars["ROBOSANDBOX_PORT"] == "19200"
    assert env_vars["ROBOSANDBOX_REQUIRE_AUTH"] == "1"
    assert env_vars["ROBOSANDBOX_AUTH_TOKEN"] == "ctrl-tok-999"
    assert env_vars["ROBOSANDBOX_OUTPUT_DIR"] == cfg.container_output_dir

    # Aliases mirror canonical keys; explicit config.env overrides win last.
    assert env_vars["SIM_PORT"] == "19200"
    assert env_vars["SIM_API_PORT"] == "19200"
    assert env_vars["SIM_REQUIRE_AUTH"] == "1"
    assert env_vars["SIM_AUTH_TOKEN"] == "ctrl-tok-999"
    assert env_vars["SIM_OUTPUT_DIR"] == cfg.container_output_dir
    assert env_vars["SIM_HOST"] == "127.0.0.1"
    assert env_vars["CUSTOM_FLAG"] == "1"

    cmd = build_docker_run_command(
        cfg,
        container_name="robosandbox-alias-test",
        host_port=19201,
        env_file=env_file,
        sandbox_id="alias-test",
    )
    assert "--read-only" in cmd
    assert "/tmp/sandbox-ext:rw,exec,nosuid,nodev,size=2g" in cmd

    # Unknown canonical env keys are rejected at config creation time.
    assert "ROBOSANDBOX_REQUIRE_AUTH" in STANDARD_CONTAINER_ENV_KEYS
    with pytest.raises(ValueError, match="unknown canonical env key"):
        DockerConfig(
            image="generic-sim-sandbox:1.0",
            env_aliases={"UNKNOWN_KEY": "SIM_FOO"},
        )


def test_for_wondersim_preset_mounts_wspkg_and_exec_ext_tmpfs(tmp_path: Path) -> None:
    wspkg_dir = tmp_path / "wondersim_pkgs"
    cache_dir = tmp_path / "wondersim_cache"
    wspkg_dir.mkdir()
    cache_dir.mkdir()
    env_file = tmp_path / "secret.env"
    env_file.write_text("ROBOSANDBOX_AUTH_TOKEN=xyz\n", encoding="utf-8")

    cfg = DockerConfig.for_wondersim(
        image="wondersim:sample-1.3.0",
        wspkg_dir=wspkg_dir,
        cache_dir=cache_dir,
        gpu="0",
    )
    assert cfg.read_only is True
    assert cfg.tmpfs_size == "8g"
    assert cfg.env["WONDERSIM_WSPKG_DIR"] == "/wondersim"
    assert "/tmp/wondersim-ext" in cfg.extra_tmpfs
    assert "exec" in cfg.extra_tmpfs["/tmp/wondersim-ext"]
    assert "uid=2000,gid=2000" in cfg.extra_tmpfs["/tmp/wondersim-ext"]

    cmd = build_docker_run_command(
        cfg,
        container_name="robosandbox-ws-preset",
        host_port=19100,
        env_file=env_file,
        sandbox_id="ws-preset",
    )
    assert f"{wspkg_dir.resolve()}:/wondersim:ro" in cmd
    assert f"{cache_dir.resolve()}:/tmp/wondersim-cache:rw" in cmd
    assert any(arg.startswith("/tmp/wondersim-ext:rw,exec,") for arg in cmd)
    assert "--renderer" in cmd and "ovrtx" in cmd
    assert "--env_cfg_type" in cmd and "dual_yam" in cmd
