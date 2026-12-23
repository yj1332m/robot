"""Launch the LeRobot policy inference node.

Examples:
    ros2 launch folding_teleop policy.launch.py
    ros2 launch folding_teleop policy.launch.py \
        checkpoint:=outputs/act_folding/checkpoints/last/pretrained_model
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    default_params = os.path.join(
        get_package_share_directory("folding_teleop"), "config", "policy_node.yaml"
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Parameter YAML file for policy_node",
            ),
            DeclareLaunchArgument(
                "checkpoint",
                default_value="outputs/act_folding/checkpoints/last/pretrained_model",
                description="LeRobot checkpoint path (pretrained_model dir or training output dir)",
            ),
            DeclareLaunchArgument(
                "device",
                default_value="auto",
                description="Inference device: auto | cuda | cpu",
            ),
            DeclareLaunchArgument(
                "control_rate",
                default_value="10.0",
                description="Action publish rate Hz (should match dataset fps)",
            ),
            Node(
                package="folding_teleop",
                executable="policy_node",
                name="policy_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "checkpoint": LaunchConfiguration("checkpoint"),
                        "device": LaunchConfiguration("device"),
                        "control_rate": ParameterValue(
                            LaunchConfiguration("control_rate"), value_type=float
                        ),
                    },
                ],
            ),
        ]
    )
