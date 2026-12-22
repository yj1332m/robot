"""VR input backends and backend registry.

Each backend implements :class:`VrBackend` and is selected by the ``backend``
ROS parameter of ``vr_bridge_node``.  To add support for a new device:

1. Create a module in this package with a subclass of ``VrBackend``.
2. Set ``name``, ``description`` and ``PARAMS`` on the class.
3. Import the class below and add it to ``BACKENDS`` (and optionally an alias
   in ``ALIASES``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Type

from .base import ControllerState, VrBackend, VrState
from .gamepad import GamepadBackend
from .mock import MockBackend
from .openvr import OpenVrBackend
from .udp import UdpBackend

BACKENDS: dict[str, Type[VrBackend]] = {
    MockBackend.name: MockBackend,
    OpenVrBackend.name: OpenVrBackend,
    GamepadBackend.name: GamepadBackend,
    UdpBackend.name: UdpBackend,
}

# Friendly names accepted for the ``backend`` parameter.
ALIASES: dict[str, str] = {
    "keyboard": "mock",
    "steamvr": "openvr",
    "vive": "openvr",
    "index": "openvr",
    "joystick": "gamepad",
    "evdev": "gamepad",
    "js": "gamepad",
    "network": "udp",
}


def resolve_backend_name(name: str) -> str:
    key = str(name).strip().lower()
    key = ALIASES.get(key, key)
    if key not in BACKENDS:
        available = ", ".join(sorted(BACKENDS))
        raise ValueError(f"unknown VR backend {name!r}; available backends: {available}")
    return key


def create_backend(
    name: str,
    params: dict[str, Any],
    logger: Any,
    reset_callback: Optional[Callable[[str], None]] = None,
) -> VrBackend:
    key = resolve_backend_name(name)
    return BACKENDS[key](params, logger, reset_callback)


__all__ = [
    "BACKENDS",
    "ALIASES",
    "ControllerState",
    "VrBackend",
    "VrState",
    "create_backend",
    "resolve_backend_name",
]
