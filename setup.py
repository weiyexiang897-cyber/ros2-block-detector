from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'block_detector'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='向威烨',
    maintainer_email='your_email@example.com',
    description='ROS2 Humble >=60Hz block detection and 3D localization node',
    license='MIT',
    entry_points={
        'console_scripts': [
            'block_detector_node = block_detector.block_detector_node:main',
        ],
    },
)
