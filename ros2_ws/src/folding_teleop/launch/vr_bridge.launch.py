"""Launch vr_bridge_node with a selected backend.

Usage:
    ros2 launch folding_teleop vr_bridge.launch.py backend:=mock
    ros2 launch folding_teleop vr_bridge.launch.py backend:=openvr
    ros2 launch folding_teleop vr_bridge.launch.py backend:=gamepad
    ros2 launch folding_teleop vr_bridge.launch.py backend:=udp
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    default_params = os.path.join(
        get_package_share_directory("folding_teleop"), "config", "vr_bridge.yaml"
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "backend",
                default_value="mock",
                description="VR input backend: mock | openvr | gamepad | udp",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Parameter YAML file for vr_bridge_node",
            ),
            Node(
                package="folding_teleop",
                executable="vr_bridge_node",
                name="vr_bridge_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {"backend": LaunchConfiguration("backend")},
                ],
            ),
        ]
    )
