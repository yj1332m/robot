"""Mapping from simulated garment names to natural-language LeRobot task strings."""

from __future__ import annotations

GARMENT_TASKS = {
    "tshirt": "fold the t-shirt",
    "small_tshirt": "fold the small t-shirt",
    "long_sleeve": "fold the long-sleeve shirt",
    "sweatshirt": "fold the sweatshirt",
    "towel": "fold the towel",
    "pants": "fold the pants",
}

DEFAULT_TASK = "fold the t-shirt"


def task_for_garment(garment: object, fallback: str = DEFAULT_TASK) -> str:
    if isinstance(garment, str) and garment in GARMENT_TASKS:
        return GARMENT_TASKS[garment]
    return fallback
