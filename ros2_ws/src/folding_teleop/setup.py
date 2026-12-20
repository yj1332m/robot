from setuptools import find_packages, setup

package_name = "folding_teleop"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", ["config/vr_retarget.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Folding Team",
    maintainer_email="folding-team@example.com",
    description="VR retargeting node: controller poses + buttons -> robot TCP target + gripper commands.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "vr_retarget_node = folding_teleop.vr_retarget_node:main",
            "mock_vr_bridge_node = folding_teleop.mock_vr_bridge_node:main",
        ],
    },
)
