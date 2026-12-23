from setuptools import find_packages, setup

package_name = "folding_teleop"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (
            f"share/{package_name}/config",
            [
                "config/vr_retarget.yaml",
                "config/vr_bridge.yaml",
                "config/data_recorder.yaml",
                "config/policy_node.yaml",
            ],
        ),
        (
            f"share/{package_name}/launch",
            [
                "launch/vr_bridge.launch.py",
                "launch/data_recorder.launch.py",
                "launch/policy.launch.py",
            ],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Folding Team",
    maintainer_email="folding-team@example.com",
    description=(
        "VR teleoperation nodes: vr_bridge_node (pluggable VR/gamepad backends -> /vr/* topics), "
        "vr_retarget_node (controller input -> robot TCP targets + gripper commands) and "
        "data_recorder_node (teleop episodes -> LeRobot dataset)."
    ),
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "vr_bridge_node = folding_teleop.vr_bridge_node:main",
            "vr_retarget_node = folding_teleop.vr_retarget_node:main",
            "mock_vr_bridge_node = folding_teleop.mock_vr_bridge_node:main",
            "data_recorder_node = folding_teleop.data_recorder_node:main",
            "policy_node = folding_teleop.policy_node:main",
        ],
    },
)
