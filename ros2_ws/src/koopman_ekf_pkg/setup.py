from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'koopman_ekf_pkg'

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
    install_requires=['setuptools<=58.2.0'],
    zip_safe=True,
    maintainer='Anushka Gangadhar Satav',
    maintainer_email='anoushkasatav002@gmail.com',
    description='Koopman-enhanced Kalman filter localization package for TurtleBot4 Lite experiments',
    license='BSD-3-Clause',
    entry_points={
        'console_scripts': [
            'koopman_host_collector = koopman_ekf_pkg.koopman_host_collector:main',
            'koopman_kf_node = koopman_ekf_pkg.koopman_kf_node:main',
            'pid_controller_node = koopman_ekf_pkg.pid_controller:main',
            'koopman_host_logger = koopman_ekf_pkg.koopman_host_logger:main',
        ],
    },
)
