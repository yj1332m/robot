from setuptools import find_packages, setup

package_name = "folding_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (
            f"share/{package_name}/launch",
            ["launch/sim.launch.py", "launch/carry_sim.launch.py"],
        ),
        (
            f"share/{package_name}/config",
            ["config/folding_sim.yaml", "config/carry_sim.yaml"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Folding Team",
    maintainer_email="folding-team@example.com",
    description="ROS 2 bridge for the MuJoCo 4 dual-arm cloth-folding simulation.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "sim_robot_node = folding_sim.sim_robot_node:main",
        ],
    },
)
