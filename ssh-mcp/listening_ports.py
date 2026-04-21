#!/usr/bin/env python3
"""Print TCP listening ports by parsing /proc/net/tcp[6].

Used by ssh-mcp's introspect() probe — `lsof` misses listeners in some
container setups, and mawk (Debian default) lacks `strtonum` for hex
decode. This reads the kernel's own socket table directly.
"""
from __future__ import annotations

import os
from pathlib import Path


def load_ports() -> list[tuple[int, str]]:
    """Return [(port, inode)] for every TCP LISTEN socket."""
    out: list[tuple[int, str]] = []
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for line in Path(path).read_text().splitlines()[1:]:
                parts = line.split()
                if len(parts) < 10:
                    continue
                if parts[3] != "0A":  # state LISTEN
                    continue
                try:
                    port = int(parts[1].split(":")[1], 16)
                    inode = parts[9]
                    out.append((port, inode))
                except (ValueError, IndexError):
                    continue
        except FileNotFoundError:
            continue
    return out


def resolve_inode_to_process(inode: str) -> str:
    """Scan /proc/*/fd for a matching socket inode. Returns 'pid/cmd'."""
    target = f"socket:[{inode}]"
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            fd_dir = pid_dir / "fd"
            for fd in fd_dir.iterdir():
                try:
                    if os.readlink(fd) == target:
                        cmd = (pid_dir / "comm").read_text().strip()
                        return f"{pid_dir.name}/{cmd}"
                except (OSError, FileNotFoundError):
                    continue
        except (PermissionError, FileNotFoundError):
            continue
    return "-"


def main() -> None:
    # Deduplicate by port; some ports appear in both v4 and v6 tables
    seen: dict[int, str] = {}
    for port, inode in load_ports():
        if port not in seen:
            seen[port] = inode
    rows = []
    for port, inode in sorted(seen.items()):
        owner = resolve_inode_to_process(inode) if os.geteuid() == 0 else "?"
        rows.append(f"{port:>6}  {owner}")
    print("  PORT  OWNER")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
