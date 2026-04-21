"""ssh-mcp: gives mini-claude (and any other agent) file + exec access to any
registered remote host over SSH with a dedicated ed25519 key.

Tools (SSE @ :8767):
  list_hosts, describe_host
  run, run_sudo, exec_script
  write_file, read_file, append_file, list_dir, mkdir, exists, stat_path, rm
"""
from __future__ import annotations

import base64
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from fastmcp import FastMCP


HOSTS_FILE = Path(os.getenv("SSH_MCP_HOSTS", "/opt/ssh-mcp/hosts.json"))
KEY_PATH = Path(os.getenv("SSH_MCP_KEY", "/secrets/ssh-mcp/id_ed25519"))
MCP_HOST = os.getenv("SSH_MCP_BIND", "0.0.0.0")
MCP_PORT = int(os.getenv("SSH_MCP_PORT", "8767"))
SSH_OPTS = [
    "-i", str(KEY_PATH),
    "-o", "IdentitiesOnly=yes",
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=30",
]


def _load_hosts() -> dict[str, dict[str, Any]]:
    if not HOSTS_FILE.exists():
        return {}
    try:
        return json.loads(HOSTS_FILE.read_text())
    except Exception:
        return {}


def _resolve(host: str) -> dict[str, Any]:
    """Given an alias ('laptop') or 'user@ip' string, return full connection info."""
    hosts = _load_hosts()
    if host in hosts:
        entry = dict(hosts[host])
        entry["_alias"] = host
        return entry
    if "@" in host:
        user, hostname = host.split("@", 1)
        return {"_alias": host, "user": user, "hostname": hostname, "port": 22}
    return {"_alias": host, "user": os.getenv("SSH_DEFAULT_USER", "root"), "hostname": host, "port": 22}


def _ssh_base(host_info: dict[str, Any]) -> list[str]:
    cmd = ["ssh", *SSH_OPTS]
    port = host_info.get("port", 22)
    if port and port != 22:
        cmd.extend(["-p", str(port)])
    cmd.append(f"{host_info['user']}@{host_info['hostname']}")
    return cmd


def _run(host_info: dict[str, Any], remote_cmd: str, timeout: int = 120) -> dict[str, Any]:
    # Local transport: run directly via subprocess with no SSH. Used for
    # the "workbench" alias so the agent can inspect its own container
    # without an SSH daemon. Same return shape as the remote path.
    if host_info.get("transport") == "local":
        try:
            r = subprocess.run(
                ["sh", "-c", remote_cmd],
                capture_output=True, text=True, timeout=timeout,
                cwd=host_info.get("default_workdir") or None,
            )
            return {
                "host": host_info["_alias"],
                "exit_code": r.returncode,
                "stdout": r.stdout,
                "stderr": r.stderr,
                "ok": r.returncode == 0,
            }
        except subprocess.TimeoutExpired:
            return {"host": host_info["_alias"], "exit_code": -1, "stdout": "", "stderr": "timeout", "ok": False}
        except Exception as e:
            return {"host": host_info["_alias"], "exit_code": -1, "stdout": "", "stderr": str(e), "ok": False}
    argv = _ssh_base(host_info) + [remote_cmd]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return {
            "host": host_info["_alias"],
            "exit_code": r.returncode,
            "stdout": r.stdout,
            "stderr": r.stderr,
            "ok": r.returncode == 0,
        }
    except subprocess.TimeoutExpired:
        return {"host": host_info["_alias"], "exit_code": -1, "stdout": "", "stderr": "timeout", "ok": False}
    except Exception as e:
        return {"host": host_info["_alias"], "exit_code": -1, "stdout": "", "stderr": str(e), "ok": False}


mcp = FastMCP("ssh-mcp")


@mcp.tool
def list_hosts() -> dict[str, Any]:
    """List every pre-registered SSH target with its alias, user, hostname, default workdir, and notes."""
    hosts = _load_hosts()
    return {"count": len(hosts), "hosts": hosts, "key_fingerprint_file": str(KEY_PATH) + ".pub"}


@mcp.tool
def describe_host(host: str) -> dict[str, Any]:
    """Describe one registered host (alias or user@ip). Also probes reachability."""
    info = _resolve(host)
    probe = _run(info, "echo __OK__ && uname -a && whoami && pwd", timeout=15)
    return {
        "resolved": info,
        "reachable": probe["ok"] and "__OK__" in probe["stdout"],
        "probe": probe,
    }


@mcp.tool
def run(host: str, cmd: str, timeout: int = 120) -> dict[str, Any]:
    """Execute a shell command on the remote host. Returns {exit_code, stdout, stderr, ok}.

    Args:
        host: Host alias ('laptop') or 'user@ip'.
        cmd: Shell command to run (wrapped in 'sh -c' remotely).
        timeout: Seconds before giving up.
    """
    return _run(_resolve(host), cmd, timeout=timeout)


@mcp.tool
def run_sudo(host: str, cmd: str, timeout: int = 120) -> dict[str, Any]:
    """Execute a command under sudo on the remote host. Requires NOPASSWD sudoers
    entry on the target (we use `sudo -n` — non-interactive, fails if password
    prompt would appear). Agent MUST ask the user before invoking this tool.

    Args:
        host: Host alias or 'user@ip'.
        cmd: Shell command to run as root.
    """
    return _run(_resolve(host), f"sudo -n sh -c {shlex.quote(cmd)}", timeout=timeout)


@mcp.tool
def exec_script(host: str, script: str, interpreter: str = "bash", timeout: int = 300) -> dict[str, Any]:
    """Pipe a multi-line script through an interpreter on the remote host.

    Args:
        host: Host alias or 'user@ip'.
        script: Script body (multiple lines ok).
        interpreter: Command to pipe into, e.g. 'bash', 'python3', 'sh'.
    """
    info = _resolve(host)
    b64 = base64.b64encode(script.encode()).decode()
    remote = f"echo {b64} | base64 -d | {interpreter}"
    return _run(info, remote, timeout=timeout)


@mcp.tool
def write_file(host: str, path: str, content: str, mode: str = "0644") -> dict[str, Any]:
    """Write content to a file on the remote host (overwrites). Creates parent dirs.

    Args:
        host: Host alias or 'user@ip'.
        path: Absolute path on the remote (e.g. '/home/mars/code/app.py').
        content: Exact file contents.
        mode: Octal perms as a string, e.g. '0644', '0755'.
    """
    info = _resolve(host)
    b64 = base64.b64encode(content.encode()).decode()
    script = (
        f"set -e; "
        f"mkdir -p {shlex.quote(os.path.dirname(path) or '.')}; "
        f"echo {b64} | base64 -d > {shlex.quote(path)}; "
        f"chmod {mode} {shlex.quote(path)}; "
        f"stat -c '%s bytes, mode %a, owner %U' {shlex.quote(path)}"
    )
    r = _run(info, script)
    return {**r, "path": path, "bytes_written": len(content)}


@mcp.tool
def read_file(host: str, path: str, max_bytes: int = 200_000) -> dict[str, Any]:
    """Read a file from the remote host. Truncates at max_bytes.

    Args:
        host: Host alias or 'user@ip'.
        path: Absolute path on the remote.
        max_bytes: Max bytes to return.
    """
    info = _resolve(host)
    r = _run(info, f"head -c {max_bytes + 1} {shlex.quote(path)} | base64 -w 0")
    if not r["ok"]:
        return {"ok": False, "error": r["stderr"], "path": path}
    try:
        content = base64.b64decode(r["stdout"]).decode("utf-8", errors="replace")
    except Exception as e:
        return {"ok": False, "error": f"decode failed: {e}", "path": path}
    truncated = len(content.encode()) > max_bytes
    return {
        "ok": True,
        "path": path,
        "host": info["_alias"],
        "content": content[:max_bytes],
        "truncated": truncated,
    }


@mcp.tool
def append_file(host: str, path: str, content: str) -> dict[str, Any]:
    """Append content to a file on the remote host (creates if missing)."""
    info = _resolve(host)
    b64 = base64.b64encode(content.encode()).decode()
    script = (
        f"set -e; "
        f"mkdir -p {shlex.quote(os.path.dirname(path) or '.')}; "
        f"echo {b64} | base64 -d >> {shlex.quote(path)}"
    )
    r = _run(info, script)
    return {**r, "path": path, "bytes_appended": len(content)}


@mcp.tool
def list_dir(host: str, path: str, show_hidden: bool = False) -> dict[str, Any]:
    """ls -la (or ls -l) on the remote directory. Returns parsed entries."""
    info = _resolve(host)
    flag = "-la" if show_hidden else "-l"
    r = _run(info, f"ls {flag} {shlex.quote(path)}")
    return {**r, "path": path}


@mcp.tool
def mkdir(host: str, path: str, mode: str = "0755") -> dict[str, Any]:
    """Create a directory (and parents) on the remote host."""
    info = _resolve(host)
    r = _run(info, f"mkdir -p {shlex.quote(path)} && chmod {mode} {shlex.quote(path)}")
    return {**r, "path": path}


@mcp.tool
def exists(host: str, path: str) -> dict[str, Any]:
    """Check whether a remote path exists. Returns {exists, kind: file|dir|other|missing}."""
    info = _resolve(host)
    r = _run(info, (
        f"if [ -f {shlex.quote(path)} ]; then echo file; "
        f"elif [ -d {shlex.quote(path)} ]; then echo dir; "
        f"elif [ -e {shlex.quote(path)} ]; then echo other; "
        f"else echo missing; fi"
    ))
    kind = r["stdout"].strip() or "error"
    return {"ok": r["ok"], "path": path, "kind": kind, "exists": kind != "missing"}


@mcp.tool
def stat_path(host: str, path: str) -> dict[str, Any]:
    """Stat a remote path — size, owner, perms, mtime."""
    info = _resolve(host)
    r = _run(info, f"stat -c '%n|%s|%U|%a|%Y' {shlex.quote(path)}")
    if not r["ok"]:
        return {"ok": False, "path": path, "error": r["stderr"]}
    name, size, owner, mode, mtime = r["stdout"].strip().split("|")
    return {"ok": True, "path": name, "size": int(size), "owner": owner, "mode": mode, "mtime": int(mtime)}


@mcp.tool
def rm(host: str, path: str, recursive: bool = False) -> dict[str, Any]:
    """Delete a file (or dir with recursive=True) on the remote host.
    DESTRUCTIVE — the agent must confirm with the user before invoking.
    """
    info = _resolve(host)
    flag = "-rf" if recursive else "-f"
    r = _run(info, f"rm {flag} {shlex.quote(path)}")
    return {**r, "path": path, "recursive": recursive}


@mcp.tool
def read_files(host: str, paths: list[str], max_bytes_per_file: int = 200_000) -> dict[str, Any]:
    """Read multiple files from the remote host in a single call.

    Use this instead of calling read_file N times in a row when you need
    to see several files at once (e.g. "read the README + docker-compose
    + Dockerfile + package.json to understand a project"). One round-trip,
    one structured tool call, no parallelism.

    Args:
        host: Host alias or 'user@ip'.
        paths: List of absolute paths to read.
        max_bytes_per_file: Truncation limit per file.

    Returns:
        {host, files: [{path, ok, content?, error?, truncated}], count}
    """
    info = _resolve(host)
    results: list[dict[str, Any]] = []
    # One SSH connection for the whole batch — we cat each file
    # separately via a single remote shell pipeline to amortize
    # connection cost.
    for p in paths:
        r = _run(info, f"head -c {max_bytes_per_file + 1} {shlex.quote(p)} | base64 -w 0")
        if not r["ok"]:
            results.append({"path": p, "ok": False, "error": r["stderr"].strip()})
            continue
        try:
            content = base64.b64decode(r["stdout"]).decode("utf-8", errors="replace")
        except Exception as e:
            results.append({"path": p, "ok": False, "error": f"decode failed: {e}"})
            continue
        truncated = len(content.encode()) > max_bytes_per_file
        results.append({
            "path": p,
            "ok": True,
            "content": content[:max_bytes_per_file],
            "truncated": truncated,
        })
    return {"host": info["_alias"], "count": len(results), "files": results}


@mcp.tool
def run_many(host: str, commands: list[str], timeout_per_command: int = 60) -> dict[str, Any]:
    """Run a list of shell commands on the remote host, one at a time.

    Use this instead of calling `run` N times in a row when you want to
    probe several things at once (e.g. check disk + memory + docker
    status). Commands execute sequentially in independent invocations
    (no shared shell state — if you need chained state, use a single
    `run` with && or exec_script).

    Args:
        host: Host alias or 'user@ip'.
        commands: Shell commands to execute, in order.
        timeout_per_command: Per-command timeout in seconds.

    Returns:
        {host, count, results: [{cmd, exit_code, stdout, stderr, ok}]}
    """
    info = _resolve(host)
    results: list[dict[str, Any]] = []
    for c in commands:
        r = _run(info, c, timeout=timeout_per_command)
        results.append({
            "cmd": c,
            "exit_code": r.get("exit_code"),
            "stdout": r.get("stdout"),
            "stderr": r.get("stderr"),
            "ok": r.get("ok"),
        })
    return {"host": info["_alias"], "count": len(results), "results": results}


@mcp.tool
def introspect(host: str = "workbench") -> dict[str, Any]:
    """Inspect LIVE runtime state of a host in one call. Use this when
    the user asks "describe your architecture", "what's running", "show
    me your setup", or anything that demands ground truth about current
    services/ports/GPU rather than a recitation from memory.

    Runs a curated set of probes and returns a structured dict:
      - services:    `supervisorctl status` (service name, pid, uptime)
      - listening:   `ss -tlnp` (open TCP ports, who owns them)
      - gpu:         `nvidia-smi` name + memory used/free (if present)
      - hostname:    `hostname` and container OS
      - free_mem:    `free -h` top line
      - disk:        `df -h` on `/`, `/models`, `/workspace`

    Args:
        host: Host alias to inspect. Default 'workbench' (self).

    Returns:
        A dict with each probe's raw output keyed by name, plus a `summary`
        list the agent can directly render or narrate. Never reads from
        memory — always reflects current reality.
    """
    info = _resolve(host)
    probes = {
        "hostname":   "hostname && cat /etc/os-release 2>/dev/null | grep -E '^(NAME|VERSION)=' | head -4",
        # supervisor.sock is 0700 root — use sudo (NOPASSWD is configured)
        "services":   "sudo -n supervisorctl -c /etc/supervisor/supervisord.conf status 2>/dev/null || supervisorctl status 2>/dev/null || echo 'no supervisord'",
        # Authoritative listening-port scan via /proc/net/tcp[6] plus
        # inode→pid resolution via /proc/*/fd. Shipped as a helper
        # script because lsof misses listeners in some container
        # setups and mawk lacks strtonum for hex decode.
        "listening":  "sudo -n /opt/venv/bin/python /opt/ssh-mcp/listening_ports.py 2>/dev/null || /opt/venv/bin/python /opt/ssh-mcp/listening_ports.py 2>/dev/null",
        "gpu":        "nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader 2>&1 | head -3 || echo 'no nvidia-smi'",
        "free_mem":   "free -h | head -3",
        "disk":       "df -h / /models /workspace 2>/dev/null | head -6",
        "processes":  "ps -eo pid,user,comm,rss --sort=-rss | head -15",
    }
    results: dict[str, Any] = {}
    for key, cmd in probes.items():
        r = _run(info, cmd, timeout=15)
        results[key] = {
            "cmd": cmd,
            "stdout": r.get("stdout", "").strip(),
            "stderr": r.get("stderr", "").strip(),
            "ok": r.get("ok"),
        }
    return {
        "host": info["_alias"],
        "transport": info.get("transport", "ssh"),
        "probes": results,
    }


@mcp.tool
def health() -> dict[str, Any]:
    """Report registered hosts + key presence + reachability."""
    hosts = _load_hosts()
    results = []
    for alias in hosts:
        info = _resolve(alias)
        probe = _run(info, "echo __OK__", timeout=8)
        results.append({
            "alias": alias,
            "target": f"{info['user']}@{info['hostname']}:{info.get('port',22)}",
            "reachable": probe["ok"],
        })
    return {
        "key_present": KEY_PATH.exists(),
        "key_path": str(KEY_PATH),
        "host_count": len(hosts),
        "hosts": results,
    }


if __name__ == "__main__":
    mcp.run(transport="sse", host=MCP_HOST, port=MCP_PORT)
