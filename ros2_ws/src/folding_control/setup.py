from setuptools import find_packages, setup

package_name = "folding_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", ["config/arm_controller.yaml"]),
        (f"share/{package_name}/launch", ["launch/arm_controllers.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Folding Team",
    maintainer_email="folding-team@example.com",
    description="IK-based arm controller: TCP target pose -> joint trajectory.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "arm_controller_node = folding_control.arm_controller_node:main",
        ],
    },
)
