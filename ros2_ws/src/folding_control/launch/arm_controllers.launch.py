"""Launch left and right arm_controller_node instances."""

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description() -> LaunchDescription:
    param_file = f"{get_package_share_directory('folding_control')}/config/arm_controller.yaml"
    nodes = []
    for arm in ("left", "right"):
        nodes.append(
            Node(
                package="folding_control",
                executable="arm_controller_node",
                name=f"{arm}_arm_controller",
                output="screen",
                parameters=[param_file],
            )
        )
    return LaunchDescription(nodes)
