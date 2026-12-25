"""Launch the LeRobot-format data recorder node.

Examples:
    ros2 launch folding_teleop data_recorder.launch.py
    ros2 launch folding_teleop data_recorder.launch.py dataset_root:=/path/to/data
    ros2 launch folding_teleop data_recorder.launch.py task:="fold the shirt"
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    default_params = os.path.join(
        get_package_share_directory("folding_teleop"), "config", "data_recorder.yaml"
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Parameter YAML file for data_recorder_node",
            ),
            DeclareLaunchArgument(
                "dataset_root",
                default_value="datasets/dual_arm_folding_3cam",
                description="Dataset output directory (default: three-camera folding dataset)",
            ),
            DeclareLaunchArgument(
                "repo_id",
                default_value="local/dual_arm_folding",
                description="LeRobot repo_id stored in dataset metadata",
            ),
            DeclareLaunchArgument(
                "task",
                default_value="fold the t-shirt",
                description="Natural-language task string stored in the dataset",
            ),
            Node(
                package="folding_teleop",
                executable="data_recorder_node",
                name="data_recorder_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "dataset_root": LaunchConfiguration("dataset_root"),
                        "repo_id": LaunchConfiguration("repo_id"),
                        "task": LaunchConfiguration("task"),
                    },
                ],
            ),
        ]
    )
