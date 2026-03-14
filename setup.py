"""
Setup script for AECRL

Install with: pip install -e .
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_path = Path(__file__).parent / "README.md"
long_description = ""
if readme_path.exists():
    with open(readme_path, "r", encoding="utf-8") as f:
        long_description = f.read()

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_path.exists():
    with open(requirements_path, "r", encoding="utf-8") as f:
        requirements = [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        ]

setup(
    name="aecrl",
    version="1.0.0",
    author="Riyad",
    description="Adaptive Entropy-Guided Curriculum Reinforcement Learning for Small Reasoning Models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/aecrl",
    packages=find_packages(include=["src", "src.*", "scripts", "scripts.*"], exclude=["tests", "tests.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.12.0",
            "flake8>=7.0.0",
            "mypy>=1.8.0",
        ],
        "notebooks": [
            "jupyter>=1.0.0",
            "ipykernel>=6.28.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "aecrl-train=scripts.train:main",
        ],
    },
)
