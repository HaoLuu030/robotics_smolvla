# Robotics SmolVLA

A robotics simulation and data collection project using the SO101 robotic arm, NVIDIA Isaac Sim, and the Hugging Face LeRobot ecosystem.

## Project Objectives

- Simulate the SO101 robotic arm.
- Develop a simulation interface for data collection.
- Implement environment and object position randomization.
- Generate robotic manipulation datasets.
- Prepare datasets for future SmolVLA training and evaluation.

## Project Structure

```text
robotics_smolvla/
├── data_collector/
│   ├── simulator.py
│   └── inspect_simulation.py
├── so101-tabletop-isaac/    # Git submodule
├── environment.yml
├── requirements.txt
├── requirements.snapshot.txt
├── install.sh
├── .gitignore
├── .gitmodules
└── README.md
```

## Reference Environment

| Component | Version |
|---|---|
| Operating System | Ubuntu 25.04 |
| GPU | NVIDIA RTX 4080, 16 GB |
| NVIDIA Driver | 580.95.05 |
| Python | 3.12 |
| Isaac Sim | 6.2.0.0 |
| PyTorch | 2.11.0+cu130 |
| CUDA Runtime | 13.0 |
| NumPy | 2.3.1 |
| Gymnasium | 1.4.0 |

Ubuntu 24.04 LTS is recommended for new installations. The reference configuration describes the original development machine, not a universal minimum hardware requirement.

## Prerequisites

- Compatible NVIDIA GPU and driver
- Conda or Miniconda
- Git
- Git LFS
- Sufficient disk space for Isaac Sim and its dependencies

Install the required system packages on a compatible Ubuntu system:

```bash
sudo apt-get update
sudo apt-get install -y \
    git \
    git-lfs \
    libxt6 \
    libopengl0 \
    libglu1-mesa
```

Initialize Git LFS:

```bash
git lfs install
```

## Installation

Clone the repository, including its submodules:

```bash
git clone --recurse-submodules https://github.com/YOUR_USERNAME/robotics_smolvla.git
cd robotics_smolvla
```

Run the installation script:

```bash
bash install.sh
```

Activate the environment:

```bash
conda activate "$PWD/conda/envs/so101-isaac"
```

The installation script creates an isolated Conda environment, installs CUDA-enabled PyTorch, installs the simulation dependencies, and checks dependency consistency and GPU availability.

The automated installation procedure has not yet been validated through a complete clean installation.

## Verify the Environment

```bash
python --version
python -m pip check
```

Verify GPU accessibility:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

## Simulation Dependency

The project uses the following external simulation repository as a Git submodule:

https://huggingface.co/spaces/lerobot/so101-tabletop-isaac

The simulation is pinned to commit:

```text
5703c30b6cdf07c5de62be21152f99ba87c010be
```

If the repository was cloned without its submodules, initialize them using:

```bash
git submodule update --init --recursive
```

## Dependency Management

- `environment.yml`: Python runtime and Conda configuration.
- `requirements.txt`: Direct Python dependencies and upstream requirements.
- `requirements.snapshot.txt`: Reference snapshot of installed Python packages.
- `install.sh`: Automated installation procedure.
- `.gitmodules`: External source code dependencies.
- `.gitignore`: Excludes installed environments, caches and generated files.

Installed dependencies and generated datasets are not stored in Git.

## Development Roadmap

- [x] Set up Isaac Sim.
- [x] Integrate SO101 tabletop simulation.
- [x] Create a simulation interface.
- [x] Configure Git submodules.
- [x] Prepare automated environment installation.
- [ ] Validate clean installation.
- [ ] Implement environment randomization.
- [ ] Implement episode-based data collection.
- [ ] Implement dataset storage and validation.
- [ ] Integrate LeRobot datasets.
- [ ] Train and evaluate SmolVLA.

## Acknowledgments

- NVIDIA Isaac Sim
- Hugging Face LeRobot
- SO101 Tabletop Isaac Simulation

Third-party source code and assets remain subject to their respective licenses.
