#!/bin/bash

# Optional: Remove old env if it exists
conda deactivate
conda env remove -n eagermot_envs -y

# Create new env with Python 3.7
conda create -n eagermot_envs python=3.7 -y
conda activate eagermot_envs

# Step 1: Install compatible packages via conda
conda install -y -c conda-forge \
    numpy=1.17.2 \
    scipy=1.2.0 \
    pillow=6.2.0 \
    opencv=4.2.0 \
    shapely=1.7.0

# Step 2: Install remaining pip-only packages
pip install \
    filterpy==1.4.5 \
    glob2==0.6 \
    more-itertools==7.2.0 \
    numba==0.46.0 \
    nuscenes-devkit==1.1.0 \
    pyquaternion==0.9.5

echo "✅ Environment eagermot_envs setup complete with Python 3.7 and all dependencies."
