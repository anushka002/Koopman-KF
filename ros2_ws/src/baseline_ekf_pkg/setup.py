from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'baseline_ekf_pkg'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Anushka Gangadhar Satav',
    maintainer_email='anoushkasatav002@gmail.com',
    description='Baseline EKF localization package for TurtleBot4 Lite experiments',
    license='BSD-3-Clause',
    entry_points={
        'console_scripts': [
            'baseline_ekf_node = baseline_ekf_pkg.baseline_ekf_node:main',
            'scan_to_map_icp_node = baseline_ekf_pkg.scan_to_map_icp_node:main',
            'host_logger = baseline_ekf_pkg.host_logger:main',
            'pid_controller_node = baseline_ekf_pkg.pid_controller:main',
            'trajectory_node = baseline_ekf_pkg.trajectory_node:main',
        ],
    },
)
