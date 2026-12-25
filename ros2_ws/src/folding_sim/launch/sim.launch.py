"""Launch the MuJoCo 4 folding simulation bridge node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description() -> LaunchDescription:
    param_file = f"{get_package_share_directory('folding_sim')}/config/folding_sim.yaml"
    publish_camera = LaunchConfiguration("publish_camera")
    show_viewer = LaunchConfiguration("show_viewer")
    randomize = LaunchConfiguration("randomize")
    control_rate = LaunchConfiguration("control_rate")
    env_type = LaunchConfiguration("env_type")
    return LaunchDescription(
        [
            DeclareLaunchArgument("publish_camera", default_value="true"),
            DeclareLaunchArgument("show_viewer", default_value="false"),
            DeclareLaunchArgument("randomize", default_value="true"),
            DeclareLaunchArgument("control_rate", default_value="30.0"),
            DeclareLaunchArgument("env_type", default_value="folding"),
            Node(
                package="folding_sim",
                executable="sim_robot_node",
                name="sim_robot_node",
                output="screen",
                parameters=[
                    param_file,
                    {"publish_camera": ParameterValue(publish_camera, value_type=bool)},
                    {"show_viewer": ParameterValue(show_viewer, value_type=bool)},
                    {"randomize": ParameterValue(randomize, value_type=bool)},
                    {"control_rate": ParameterValue(control_rate, value_type=float)},
                    {"env_type": LaunchConfiguration("env_type")},
                ],
            ),
        ]
    )
