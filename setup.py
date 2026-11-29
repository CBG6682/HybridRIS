import os
from setuptools import find_packages, setup

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def load_requirements(filename: str = "requirements.txt"):
    """Load runtime package requirements while skipping comments and blanks."""
    req_path = os.path.join(THIS_DIR, filename)
    if not os.path.isfile(req_path):
        return []
    reqs = []
    with open(req_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                reqs.append(line)
    return reqs


setup(
    name="hybridris",
    version="0.1.0",
    description="Hardware-Aware Hybrid Referring Image Segmentation with Varlen Gated DeltaNet and Varlen FlashAttention",
    author="CBG6682",
    license="Apache-2.0",
    packages=find_packages(include=["hybridris", "hybridris.*"]),
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=load_requirements(),
)
