"""
Setup script for anomaly_detector package
"""
from setuptools import setup, find_packages

setup(
    name="anomaly_detector",
    version="1.0.0",
    author="Rithwik",
    description="PyTorch-based anomaly detection for chip simulation patterns",
    packages=find_packages(exclude=["tests", "scripts"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "tqdm>=4.65.0",
    ],
)