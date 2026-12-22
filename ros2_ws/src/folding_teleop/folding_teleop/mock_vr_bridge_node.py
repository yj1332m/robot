#!/usr/bin/env python3
"""Mock VR bridge node (backward-compatible entry point).

Runs ``vr_bridge_node`` with the ``mock`` backend (keyboard-driven, no VR
hardware).  See ``folding_teleop.mock.MockBackend`` for the key bindings.
"""

from __future__ import annotations

from typing import Optional

from .vr_bridge_node import main as bridge_main


def main(args: Optional[list[str]] = None) -> None:
    bridge_main(args=args, default_backend="mock")


if __name__ == "__main__":
    main()
