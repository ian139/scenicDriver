from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.remote import cmux_vast_host


def make_up_args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "task_name": "retry-smoke",
        "offer_query": "num_gpus=1",
        "offer_id": None,
        "allocation_attempts": 2,
        "image": "ian139/scenicdriver-remote-training:smoke",
        "disk_gb": 32,
        "identity_file": "~/.ssh/id_ed25519",
        "ssh_public_key": "~/.ssh/id_ed25519.pub",
        "local_secrets_env_file": ".secrets/aws.env",
        "remote_repo_dir": "/workspace/scenic-drive",
        "branch": "Ian139/RemoteTraining",
        "workspace_cwd": "/tmp/scenic-drive",
        "cmux_focus": False,
        "timeout_seconds": 600,
        "bootstrap_timeout_seconds": 600,
        "bootstrap": "none",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def completed(
    stdout: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=""
    )


@pytest.fixture(autouse=True)
def isolated_state_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cmux_vast_host, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cmux_vast_host, "STATE_DIR", tmp_path / ".cmux-vast" / "state")
    monkeypatch.setattr(
        cmux_vast_host, "ARTIFACTS_DIR", tmp_path / ".cmux-vast" / "artifacts"
    )


def make_target() -> cmux_vast_host.SshTarget:
    return cmux_vast_host.SshTarget(
        host="ssh3.vast.ai",
        port=12908,
        user="root",
        identity_file="/tmp/id_ed25519",
    )


class FakeSubprocess:
    """Records argv and answers ssh/scp like OpenSSH with a given host-key verdict."""

    def __init__(self, *, host_trusted: bool) -> None:
        self.host_trusted = host_trusted
        self.commands: list[list[str]] = []

    def __call__(
        self, command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        assert "StrictHostKeyChecking=yes" in command
        if not self.host_trusted:
            return subprocess.CompletedProcess(
                command,
                255,
                stdout="",
                stderr="No ED25519 host key is known for [ssh3.vast.ai]:12908.\nHost key verification failed.\n",
            )
        stdout = "vast-ssh-ok\n" if command[-1] == "echo vast-ssh-ok" else ""
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")


def test_ssh_commands_require_trusted_host_keys() -> None:
    target = make_target()

    for command in (cmux_vast_host.ssh_base(target), cmux_vast_host.scp_base(target)):
        assert "StrictHostKeyChecking=yes" in command
        assert not any(option.startswith("UserKnownHostsFile") for option in command)
        assert "StrictHostKeyChecking=no" not in command


def test_copy_secrets_refuses_transfer_to_unauthenticated_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = tmp_path / "aws.env"
    secrets.write_text("AWS_SECRET_ACCESS_KEY=secret\n")
    fake = FakeSubprocess(host_trusted=False)
    monkeypatch.setattr(cmux_vast_host.subprocess, "run", fake)

    with pytest.raises(RuntimeError, match="Host key verification failed"):
        cmux_vast_host.copy_secrets(
            make_target(), str(secrets), "/root/.scenic/aws.env"
        )

    assert [command[0] for command in fake.commands] == ["ssh"]
    assert not any(str(secrets) in command for command in fake.commands)


def test_copy_secrets_transfers_only_after_strict_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = tmp_path / "aws.env"
    secrets.write_text("AWS_SECRET_ACCESS_KEY=secret\n")
    fake = FakeSubprocess(host_trusted=True)
    monkeypatch.setattr(cmux_vast_host.subprocess, "run", fake)

    cmux_vast_host.copy_secrets(make_target(), str(secrets), "/root/.scenic/aws.env")

    assert [command[0] for command in fake.commands] == ["ssh", "scp"]
    assert str(secrets) in fake.commands[1]


def test_wait_for_ssh_fails_fast_on_untrusted_host_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeSubprocess(host_trusted=False)
    monkeypatch.setattr(cmux_vast_host.subprocess, "run", fake)
    monkeypatch.setattr(
        cmux_vast_host.time,
        "sleep",
        lambda _: pytest.fail("must not retry an untrusted host key"),
    )

    with pytest.raises(cmux_vast_host.HostKeyUntrustedError):
        cmux_vast_host.wait_for_ssh(make_target(), 600)

    assert len(fake.commands) == 1


def test_run_command_is_killed_at_lifecycle_deadline() -> None:
    started = cmux_vast_host.time.monotonic()

    with cmux_vast_host.lifecycle_deadline(0.5):
        with pytest.raises(cmux_vast_host.LifecycleDeadlineExceeded):
            cmux_vast_host.run_command(
                [sys.executable, "-c", "import time; time.sleep(30)"]
            )
        with pytest.raises(cmux_vast_host.LifecycleDeadlineExceeded):
            cmux_vast_host.run_command([sys.executable, "-c", "pass"])

    assert cmux_vast_host.time.monotonic() - started < 10


def test_task_lock_rejects_concurrent_claim_and_start_task_does_not_allocate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allocations: list[argparse.Namespace] = []
    monkeypatch.setattr(cmux_vast_host, "do_up", lambda args: allocations.append(args))
    args = argparse.Namespace(
        task_name="claimed", workspace_name=None, bootstrap="full"
    )

    with cmux_vast_host.task_lock("claimed"):
        with pytest.raises(cmux_vast_host.TaskLockedError):
            with cmux_vast_host.task_lock("claimed"):
                pass
        assert cmux_vast_host.handle_start_task(args) == 1

    assert allocations == []
    with cmux_vast_host.task_lock("claimed"):
        pass


def test_select_offer_id_at_returns_indexed_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run_command(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        assert command[:3] == ["vastai", "search", "offers"]
        return completed('[{"id": 101}, {"id": 202}]')

    monkeypatch.setattr(cmux_vast_host, "run_command", fake_run_command)

    assert cmux_vast_host.select_offer_id_at("num_gpus=1", 1) == 202
    with pytest.raises(SystemExit, match="No Vast offers matched query"):
        cmux_vast_host.select_offer_id_at("num_gpus=1", 2)


def test_endpoint_wait_fails_fast_for_stopped_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cmux_vast_host,
        "show_instance",
        lambda _instance_id: {
            "actual_status": None,
            "cur_state": "stopped",
            "intended_status": "stopped",
        },
    )
    monkeypatch.setattr(
        cmux_vast_host,
        "ssh_url_for_instance",
        lambda _instance_id: ("ssh2.vast.ai", 10022),
    )

    with pytest.raises(RuntimeError, match="stopped before SSH"):
        cmux_vast_host.wait_for_instance_endpoint(123, 60)


def test_do_up_retries_destroying_failed_ssh_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = make_up_args()
    created = iter([111, 222])
    endpoint_calls: list[int] = []
    ssh_attempts: list[cmux_vast_host.SshTarget] = []
    destroy_commands: list[list[str]] = []
    bootstrap_calls: list[str] = []
    state_writes: list[dict] = []

    monkeypatch.setattr(cmux_vast_host, "check_up_preconditions", lambda _: None)
    monkeypatch.setattr(
        cmux_vast_host,
        "create_instance",
        lambda offer_id, image, disk_gb: next(created),
    )
    monkeypatch.setattr(
        cmux_vast_host, "attach_ssh_key", lambda instance_id, public_key: None
    )
    monkeypatch.setattr(cmux_vast_host, "reboot_instance", lambda instance_id: None)
    monkeypatch.setattr(
        cmux_vast_host, "write_state", lambda state: state_writes.append(dict(state))
    )

    def fake_update_status(state: dict, status: str, **updates: object) -> None:
        state.update(updates)
        state["status"] = status
        state_writes.append(dict(state))

    def fake_run_command(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        if command[:3] == ["vastai", "search", "offers"]:
            return completed('[{"id": 9001}, {"id": 9002}]')
        if command[:3] == ["vastai", "destroy", "instance"]:
            destroy_commands.append(command)
            return completed()
        if command == ["vastai", "show", "instances", "--raw"]:
            return completed("[]")
        raise AssertionError(f"unexpected command: {command}")

    monkeypatch.setattr(cmux_vast_host, "run_command", fake_run_command)

    def fake_wait_for_instance_endpoint(
        instance_id: int, timeout_seconds: float
    ) -> tuple[str, int]:
        assert 0 < timeout_seconds <= args.timeout_seconds
        endpoint_calls.append(instance_id)
        return (f"host-{instance_id}", 22000 + instance_id)

    monkeypatch.setattr(
        cmux_vast_host, "wait_for_instance_endpoint", fake_wait_for_instance_endpoint
    )

    def fake_wait_for_ssh(
        target: cmux_vast_host.SshTarget, timeout_seconds: int
    ) -> None:
        ssh_attempts.append(target)
        if len(ssh_attempts) == 1:
            raise RuntimeError("ssh failed")

    monkeypatch.setattr(cmux_vast_host, "wait_for_ssh", fake_wait_for_ssh)

    state = cmux_vast_host.do_up(args)

    assert destroy_commands == [["vastai", "destroy", "instance", "111", "--yes"]]
    assert endpoint_calls == [111, 111, 222, 222]
    assert len(ssh_attempts) == 2
    assert bootstrap_calls == []
    assert state["status"] == "ready"
    assert state["allocation_attempt"] == 2
    assert state["ssh_host"] == "host-222"
    assert state["ssh_port"] == 22222
    assert any(
        write.get("status") == "destroyed" and write.get("instance_id") == 111
        for write in state_writes
    )


def test_do_up_never_allocates_replacement_before_destroy_is_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = make_up_args()
    created: list[int] = []
    writes: list[dict] = []

    monkeypatch.setattr(cmux_vast_host, "check_up_preconditions", lambda _: None)
    monkeypatch.setattr(cmux_vast_host, "DESTROY_CONFIRM_TIMEOUT_SECONDS", 5)
    monkeypatch.setattr(cmux_vast_host.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        cmux_vast_host, "write_state", lambda state: writes.append(dict(state))
    )
    monkeypatch.setattr(
        cmux_vast_host,
        "create_instance",
        lambda offer_id, image, disk_gb: created.append(offer_id) or 111,
    )
    monkeypatch.setattr(
        cmux_vast_host, "attach_ssh_key", lambda instance_id, public_key: None
    )
    monkeypatch.setattr(cmux_vast_host, "reboot_instance", lambda instance_id: None)
    monkeypatch.setattr(
        cmux_vast_host,
        "wait_for_instance_endpoint",
        lambda instance_id, timeout_seconds: ("host-111", 22111),
    )

    def failing_ssh(target: cmux_vast_host.SshTarget, timeout_seconds: float) -> None:
        raise RuntimeError("ssh failed")

    def fake_run_command(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        if command[:3] == ["vastai", "search", "offers"]:
            return completed('[{"id": 9001}, {"id": 9002}]')
        if command[:3] == ["vastai", "destroy", "instance"]:
            return completed()
        if command == ["vastai", "show", "instances", "--raw"]:
            return completed('[{"id": 111, "actual_status": "running"}]')
        raise AssertionError(f"unexpected command: {command}")

    monkeypatch.setattr(cmux_vast_host, "wait_for_ssh", failing_ssh)
    monkeypatch.setattr(cmux_vast_host, "run_command", fake_run_command)

    with pytest.raises(RuntimeError, match="Not allocating a replacement"):
        cmux_vast_host.do_up(args)

    assert created == [9001]
    assert writes[-1]["status"] == "failed_kept"
    assert not any(write.get("status") == "destroyed" for write in writes)


def test_do_up_retries_create_instance_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    args = make_up_args()
    create_offer_ids: list[int] = []
    destroy_commands: list[list[str]] = []

    monkeypatch.setattr(cmux_vast_host, "check_up_preconditions", lambda _: None)
    monkeypatch.setattr(cmux_vast_host, "write_state", lambda state: None)
    monkeypatch.setattr(
        cmux_vast_host,
        "update_status",
        lambda state, status, **updates: (
            state.update(updates),
            state.update({"status": status}),
        ),
    )
    monkeypatch.setattr(
        cmux_vast_host, "attach_ssh_key", lambda instance_id, public_key: None
    )
    monkeypatch.setattr(cmux_vast_host, "reboot_instance", lambda instance_id: None)
    monkeypatch.setattr(
        cmux_vast_host,
        "wait_for_instance_endpoint",
        lambda instance_id, timeout_seconds: ("host-333", 22333),
    )
    monkeypatch.setattr(
        cmux_vast_host, "wait_for_ssh", lambda target, timeout_seconds: None
    )

    def fake_create_instance(offer_id: int, image: str, disk_gb: int) -> int:
        create_offer_ids.append(offer_id)
        if len(create_offer_ids) == 1:
            raise RuntimeError("create failed")
        return 333

    monkeypatch.setattr(cmux_vast_host, "create_instance", fake_create_instance)

    def fake_run_command(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        if command[:3] == ["vastai", "search", "offers"]:
            return completed('[{"id": 9001}, {"id": 9002}]')
        if command[:3] == ["vastai", "destroy", "instance"]:
            destroy_commands.append(command)
            return completed()
        raise AssertionError(f"unexpected command: {command}")

    monkeypatch.setattr(cmux_vast_host, "run_command", fake_run_command)

    state = cmux_vast_host.do_up(args)

    assert create_offer_ids == [9001, 9002]
    assert destroy_commands == []
    assert state["status"] == "ready"
    assert state["allocation_attempt"] == 2
    assert state["instance_id"] == 333


def test_handle_start_task_returns_after_new_bootstrap_none_host(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    state = {
        "task_name": "ssh-only",
        "status": "ready",
        "identity_file": "/tmp/id_ed25519",
        "ssh_host": "203.0.113.10",
        "ssh_port": 2222,
    }
    args = argparse.Namespace(
        task_name="ssh-only", workspace_name=None, bootstrap="none"
    )
    monkeypatch.setattr(cmux_vast_host, "maybe_load_state", lambda task_name: None)
    monkeypatch.setattr(cmux_vast_host, "do_up", lambda current_args: state)

    assert cmux_vast_host.handle_start_task(args) == 0
    output = capsys.readouterr().out
    assert "Vast host ready (bootstrap none): ssh-only" in output
    assert "ssh -i /tmp/id_ed25519 " in output
    assert "-o StrictHostKeyChecking=yes" in output
    assert output.rstrip().splitlines()[1].endswith("-p 2222 root@203.0.113.10")


def test_cmux_workspace_command_uses_documented_flags_without_running_cli() -> None:
    assert cmux_vast_host.build_cmux_workspace_command(
        "cmux-task", "/tmp/scenic-drive"
    ) == [
        "cmux",
        "new-workspace",
        "--name",
        "cmux-task",
        "--cwd",
        "/tmp/scenic-drive",
        "--focus",
        "false",
    ]


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [
        (1, ""),
        (0, "not-json"),
        (0, "{}"),
    ],
)
def test_watch_cmux_uncertainty_keeps_pending_without_teardown(
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
) -> None:
    state = {
        "task_name": "cmux-uncertain",
        "status": "workspace_pending",
        "instance_id": 12345,
        "cmux_workspace_id": "workspace-1",
        "cmux_workspace_path": "/tmp/scenic-drive",
    }
    commands: list[list[str]] = []
    copy_calls: list[dict] = []
    destroy_calls: list[dict] = []

    def fake_run_command(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return completed(stdout=stdout, returncode=returncode)

    monkeypatch.setattr(cmux_vast_host, "run_command", fake_run_command)
    monkeypatch.setattr(
        cmux_vast_host, "copy_artifacts", lambda current: copy_calls.append(current)
    )
    monkeypatch.setattr(
        cmux_vast_host,
        "destroy_instance",
        lambda current: destroy_calls.append(current),
    )

    cmux_vast_host.process_watch_state(state, destroy=True, yes=True)

    assert commands == [["cmux", "workspace", "list", "--json"]]
    assert copy_calls == []
    assert destroy_calls == []
    assert state["status"] == "workspace_pending"


def test_watch_empty_cmux_workspace_list_without_identity_keeps_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {
        "task_name": "cmux-no-identity",
        "status": "workspace_pending",
        "instance_id": 12345,
    }
    copy_calls: list[dict] = []
    destroy_calls: list[dict] = []

    monkeypatch.setattr(
        cmux_vast_host, "run_command", lambda command, **_: completed("[]")
    )
    monkeypatch.setattr(
        cmux_vast_host, "copy_artifacts", lambda current: copy_calls.append(current)
    )
    monkeypatch.setattr(
        cmux_vast_host,
        "destroy_instance",
        lambda current: destroy_calls.append(current),
    )

    cmux_vast_host.process_watch_state(state, destroy=True, yes=True)

    assert copy_calls == []
    assert destroy_calls == []
    assert state["status"] == "workspace_pending"


def test_watch_required_artifact_copy_failure_does_not_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {
        "task_name": "cmux-copy-failure",
        "status": "workspace_pending",
        "instance_id": 12345,
        "cmux_workspace_id": "workspace-1",
    }
    destroy_calls: list[dict] = []

    monkeypatch.setattr(cmux_vast_host, "workspace_closed", lambda current: True)
    monkeypatch.setattr(cmux_vast_host, "copy_artifacts", lambda current: False)
    monkeypatch.setattr(
        cmux_vast_host,
        "destroy_instance",
        lambda current: destroy_calls.append(current),
    )

    cmux_vast_host.process_watch_state(state, destroy=True, yes=True)

    assert destroy_calls == []
    assert state["status"] == "workspace_pending"


def test_watch_missing_required_remote_path_does_not_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {
        "task_name": "cmux-missing-artifact",
        "status": "workspace_pending",
        "instance_id": 12345,
        "cmux_workspace_id": "workspace-1",
        "ssh_host": "ssh5.vast.ai",
        "ssh_port": 2222,
        "identity_file": "/tmp/id_ed25519",
        "remote_repo_dir": "/workspace/scenic-drive",
    }
    copy_requests: list[tuple[str, bool]] = []
    destroy_calls: list[dict] = []

    def fake_copy_remote_path(
        target: object, remote_path: str, local_path: Path, *, required: bool
    ) -> bool:
        copy_requests.append((remote_path, required))
        return not required

    monkeypatch.setattr(cmux_vast_host, "workspace_closed", lambda current: True)
    monkeypatch.setattr(cmux_vast_host, "copy_remote_path", fake_copy_remote_path)
    monkeypatch.setattr(
        cmux_vast_host,
        "destroy_instance",
        lambda current: destroy_calls.append(current),
    )

    cmux_vast_host.process_watch_state(state, destroy=True, yes=True)

    assert any(required for _, required in copy_requests)
    assert destroy_calls == []
    assert state["status"] == "workspace_pending"


def test_watch_destroys_after_observed_workspace_disappears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {
        "task_name": "cmux-observed",
        "status": "workspace_pending",
        "instance_id": 12345,
        "cmux_workspace_ref": "workspace-ref-1",
    }
    responses = iter(
        [
            completed('[{"ref":"workspace-ref-1"}]'),
            completed('[{"ref":"unrelated-workspace"}]'),
        ]
    )
    commands: list[list[str]] = []
    writes: list[dict] = []
    copy_calls: list[dict] = []
    destroy_calls: list[dict] = []

    def fake_run_command(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return next(responses)

    def fake_copy_artifacts(current: dict) -> bool:
        copy_calls.append(current)
        return True

    def fake_destroy_instance(current: dict) -> None:
        destroy_calls.append(current)
        current["status"] = "destroyed"

    monkeypatch.setattr(cmux_vast_host, "run_command", fake_run_command)
    monkeypatch.setattr(
        cmux_vast_host, "write_state", lambda current: writes.append(dict(current))
    )
    monkeypatch.setattr(cmux_vast_host, "copy_artifacts", fake_copy_artifacts)
    monkeypatch.setattr(cmux_vast_host, "destroy_instance", fake_destroy_instance)

    cmux_vast_host.process_watch_state(state, destroy=True, yes=True)

    assert state["status"] == "workspace_pending"
    assert state["cmux_workspace_observed"] is True
    assert state["cmux_workspace_registered"] is True
    assert state["cmux_workspace_observed_ref"] == "workspace-ref-1"
    assert copy_calls == []
    assert destroy_calls == []

    cmux_vast_host.process_watch_state(state, destroy=True, yes=True)

    assert commands == [
        ["cmux", "workspace", "list", "--json"],
        ["cmux", "workspace", "list", "--json"],
    ]
    assert len(writes) == 1
    assert copy_calls == [state]
    assert destroy_calls == [state]
    assert state["status"] == "destroyed"


def test_handle_start_task_registers_workspace_and_persists_distinct_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {
        "task_name": "register-me",
        "status": "ready",
        "workspace_cwd": "/tmp/cmux-register",
        "cmux_workspace_registered": False,
        "cmux_workspace_ref": None,
        "cmux_workspace_id": None,
        **ready_host_fields(),
    }
    args = argparse.Namespace(
        task_name="register-me",
        workspace_name="registered-task",
        bootstrap="full",
    )
    writes: list[dict] = []
    commands: list[list[str]] = []

    monkeypatch.setattr(cmux_vast_host, "maybe_load_state", lambda task_name: state)
    monkeypatch.setattr(
        cmux_vast_host, "write_state", lambda current: writes.append(dict(current))
    )

    def fake_run_command(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[0] == "ssh":
            assert command[-1] == "mkdir -p /workspace/scenic-drive/scenic_artifacts"
            return completed()
        assert command[:3] == ["cmux", "rpc", "workspace.create"]
        assert json.loads(command[3]) == {
            "cwd": "/tmp/cmux-register",
            "focus": False,
            "name": "registered-task",
        }
        return completed(
            '{"workspace_ref":"cmux-ref-7","workspace_id":"6e2f3e0c-3a2d-4c9d-8f54-9a0e2f7d1b63"}'
        )

    monkeypatch.setattr(cmux_vast_host, "run_command", fake_run_command)

    assert cmux_vast_host.handle_start_task(args) == 0

    assert [command[0] for command in commands] == ["ssh", "cmux"]
    assert "workspace_handoff" in state["completed_phases"]
    assert state["status"] == "workspace_pending"
    assert state["cmux_workspace_ref"] == "cmux-ref-7"
    assert state["cmux_workspace_id"] == "6e2f3e0c-3a2d-4c9d-8f54-9a0e2f7d1b63"
    assert state["cmux_workspace_registered"] is True
    assert writes[-1]["cmux_workspace_ref"] == "cmux-ref-7"
    assert writes[-1]["cmux_workspace_id"] == "6e2f3e0c-3a2d-4c9d-8f54-9a0e2f7d1b63"
    assert writes[-1]["cmux_workspace_registered"] is True


def test_handle_start_task_registration_failure_keeps_pending_without_identity_or_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {
        "task_name": "registration-retry",
        "status": "ready",
        "workspace_cwd": "/tmp/cmux-retry",
        "cmux_workspace_registered": False,
        "cmux_workspace_ref": None,
        "cmux_workspace_id": None,
        **ready_host_fields(),
    }
    args = argparse.Namespace(
        task_name="registration-retry",
        workspace_name="retry-task",
        bootstrap="full",
    )
    destroy_calls: list[dict] = []
    writes: list[dict] = []

    monkeypatch.setattr(cmux_vast_host, "maybe_load_state", lambda task_name: state)
    monkeypatch.setattr(
        cmux_vast_host, "write_state", lambda current: writes.append(dict(current))
    )
    monkeypatch.setattr(
        cmux_vast_host,
        "destroy_instance",
        lambda current: destroy_calls.append(current),
    )
    monkeypatch.setattr(
        cmux_vast_host,
        "run_command",
        lambda command, **_: (
            completed() if command[0] == "ssh" else completed(returncode=1)
        ),
    )

    assert cmux_vast_host.handle_start_task(args) == 1

    assert state["status"] == "workspace_pending"
    assert state["cmux_workspace_ref"] is None
    assert state["cmux_workspace_id"] is None
    assert state["cmux_workspace_registered"] is False
    assert "cmux_workspace_observed_ref" not in state
    assert writes[-1]["status"] == "workspace_pending"
    assert writes[-1]["cmux_workspace_ref"] is None
    assert writes[-1]["cmux_workspace_id"] is None
    assert destroy_calls == []
    assert "workspace_handoff" not in state["completed_phases"]

    # Teardown after the failed handoff must not demand scenic_artifacts/.
    copied: list[str] = []

    def copy_all_but_workspace_outputs(
        target: object, remote_path: str, local_path: Path, *, required: bool
    ) -> bool:
        copied.append(remote_path)
        return not remote_path.endswith("/scenic_artifacts/")

    monkeypatch.setattr(cmux_vast_host, "load_state", lambda task_name: state)
    monkeypatch.setattr(
        cmux_vast_host, "copy_remote_path", copy_all_but_workspace_outputs
    )
    down_args = argparse.Namespace(
        task_name="registration-retry", destroy=True, yes=True, copy_artifacts=False
    )

    assert cmux_vast_host.handle_down(down_args) == 0
    assert "/workspace/scenic-drive/scenic_artifacts/" in copied
    assert destroy_calls == [state]


def ready_host_fields() -> dict[str, object]:
    return {
        "instance_id": 12345,
        "ssh_host": "ssh5.vast.ai",
        "ssh_port": 2222,
        "identity_file": "/tmp/id_ed25519",
        "remote_repo_dir": "/workspace/scenic-drive",
        "completed_phases": ["bootstrap", "container_validation"],
    }


@pytest.mark.parametrize("status", ["ready", "failed_kept"])
def test_down_destroy_copies_phase_required_artifacts_without_copy_flag(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    state = {"task_name": "down-guard", "status": status, **ready_host_fields()}
    requested: dict[str, bool] = {}
    destroy_calls: list[dict] = []

    def missing_remote_path(
        target: object, remote_path: str, local_path: Path, *, required: bool
    ) -> bool:
        requested[remote_path] = required
        return False

    monkeypatch.setattr(cmux_vast_host, "load_state", lambda task_name: state)
    monkeypatch.setattr(cmux_vast_host, "copy_remote_path", missing_remote_path)
    monkeypatch.setattr(
        cmux_vast_host,
        "destroy_instance",
        lambda current: destroy_calls.append(current),
    )
    args = argparse.Namespace(
        task_name="down-guard", destroy=True, yes=True, copy_artifacts=False
    )

    assert cmux_vast_host.handle_down(args) == 1

    assert requested["/workspace/scenic-drive/data/processed/regression/"] is True
    assert requested["/tmp/scenic_container_validation.json"] is True
    assert destroy_calls == []
    assert state["status"] == status


def test_handle_start_task_skips_workspace_create_when_already_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {
        "task_name": "already-registered",
        "status": "workspace_pending",
        "workspace_cwd": "/tmp/cmux-existing",
        "cmux_workspace_ref": "cmux-ref-existing",
        "cmux_workspace_id": "8b7b6d3e-cf9d-41e2-8c33-6b68f0a3b0e1",
        "cmux_workspace_registered": True,
    }
    args = argparse.Namespace(
        task_name="already-registered",
        workspace_name="existing-task",
        bootstrap="full",
    )
    commands: list[list[str]] = []

    monkeypatch.setattr(cmux_vast_host, "maybe_load_state", lambda task_name: state)
    monkeypatch.setattr(
        cmux_vast_host, "run_command", lambda command, **_: commands.append(command)
    )

    assert cmux_vast_host.handle_start_task(args) == 0

    assert commands == []
    assert state["cmux_workspace_ref"] == "cmux-ref-existing"
    assert state["cmux_workspace_id"] == "8b7b6d3e-cf9d-41e2-8c33-6b68f0a3b0e1"


def test_full_bootstrap_provisions_explicit_validation_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = cmux_vast_host.SshTarget(
        host="ssh5.vast.ai",
        port=2222,
        user="root",
        identity_file="/tmp/id_ed25519",
    )
    commands: list[str] = []
    monkeypatch.setattr(
        cmux_vast_host,
        "ssh",
        lambda current, command: commands.append(command),
    )

    cmux_vast_host.bootstrap_remote(
        target, "/workspace/scenic-drive", "/root/.scenic/aws.env"
    )

    assert len(commands) == 1
    script = commands[0]
    dataset_assignment = script.index("export SCENIC_DATASET_PATH=")
    checkpoint_assignment = script.index("export SCENIC_CHECKPOINT_PATH=")
    dataset_download = script.index('--dest "$SCENIC_DATASET_PATH"')
    checkpoint_download = script.index('--dest "$SCENIC_CHECKPOINT_PATH"')
    assert dataset_assignment < dataset_download
    assert checkpoint_assignment < checkpoint_download
    assert "--required" in script
    assert "SCENIC_CHECKPOINT_PATH" not in script[:checkpoint_assignment]
    assert "SCENIC_DATASET_PATH" not in script[:dataset_assignment]


def test_destroy_failure_persists_terminal_failed_kept_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {
        "task_name": "destroy-failure",
        "instance_id": 12345,
        "status": "done",
    }
    writes: list[dict] = []
    monkeypatch.setattr(
        cmux_vast_host, "write_state", lambda current: writes.append(dict(current))
    )

    def rejected_destroy(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        raise RuntimeError(f"Command failed: {command}")

    monkeypatch.setattr(cmux_vast_host, "run_command", rejected_destroy)

    with pytest.raises(RuntimeError, match="destroy"):
        cmux_vast_host.destroy_instance(state)

    assert state["status"] == "failed_kept"
    assert "error" in state
    assert writes[-1]["status"] == "failed_kept"


@pytest.mark.parametrize(
    ("completed_phases", "required_paths"),
    [
        ([], set()),
        (["bootstrap"], {"/workspace/scenic-drive/data/processed/regression/"}),
        (
            ["bootstrap", "container_validation", "workspace_handoff"],
            {
                "/workspace/scenic-drive/data/processed/regression/",
                "/tmp/scenic_container_validation.json",
                "/workspace/scenic-drive/scenic_artifacts/",
            },
        ),
        (
            None,
            {
                "/workspace/scenic-drive/data/processed/regression/",
                "/tmp/scenic_container_validation.json",
                "/workspace/scenic-drive/scenic_artifacts/",
            },
        ),
    ],
)
def test_teardown_requires_only_artifacts_of_completed_phases(
    monkeypatch: pytest.MonkeyPatch,
    completed_phases: list[str] | None,
    required_paths: set[str],
) -> None:
    state = {
        "task_name": "phase-aware",
        "status": "failed",
        "ssh_host": "ssh5.vast.ai",
        "ssh_port": 2222,
        "identity_file": "/tmp/id_ed25519",
        "remote_repo_dir": "/workspace/scenic-drive",
    }
    if completed_phases is not None:
        state["completed_phases"] = completed_phases
    requested: dict[str, bool] = {}

    def missing_remote_path(
        target: object, remote_path: str, local_path: Path, *, required: bool
    ) -> bool:
        requested[remote_path] = required
        return False

    monkeypatch.setattr(cmux_vast_host, "copy_remote_path", missing_remote_path)

    assert cmux_vast_host.copy_artifacts(state) is (not required_paths)
    assert {path for path, required in requested.items() if required} == required_paths
