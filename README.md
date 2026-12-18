# Robotics SmolVLA

A robotics simulation and data collection project using the SO101 robotic arm, NVIDIA Isaac Sim, and the Hugging Face LeRobot ecosystem.

The workflow is to preview and save a tabletop layout, collect pick-and-place episodes, then fine-tune SmolVLA on the exported dataset.

## Setup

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

### Install the project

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
conda activate "$HOME/miniconda3/envs/robotics_smolvla"
```

The installation script creates an isolated Conda environment, installs CUDA-enabled PyTorch, installs the simulation dependencies, and checks dependency consistency and GPU availability.

The automated installation procedure has not yet been validated through a complete clean installation.

### Verify the environment

```bash
python --version
python -m pip check
```

Verify GPU accessibility:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

## 1. Preview and save a scene

Run the following commands from the project root with the Isaac Sim Conda environment active. Coordinates are tabletop **X Y in meters**.

| Command | What it does |
|---|---|
| `python scripts/view_spawn_bounds.py view` | Opens the saved layout in Isaac Sim and stays open until you close the window. |
| `python scripts/view_spawn_bounds.py view --tray 0.32 0.15` | Previews a different tray position for this session. |
| `python scripts/view_spawn_bounds.py save --tray 0.32 0.15` | Saves the tray position to `my_scene.json` and preserves the cube settings and seed. |

Use `--scene PATH` with either command to select another scene file. Use `--cube X Y` to place just the scene's target cube at a fixed position. In the viewport, the blue rectangle shows the shared spawn area for every cube.

### Show the robot home clearance

The home-clearance ring is hidden by default. Add this switch to show it in purple:

```bash
python scripts/view_spawn_bounds.py view --show-home-clearance
```

The ring marks a reserved area near the arm's starting pose. Its radius includes the cube's footprint, so the line represents the limit for cube centers. The switch changes only the preview. The current sampler checks clearance around the tray and between cubes. The home-area check is commented out in [the randomizer](data_collector/randomizer.py).

### Change the spawn bounds

Pass `--x-range MIN MAX` or `--y-range MIN MAX` to change the limits in meters. Each option can be set on its own.

```bash
python scripts/view_spawn_bounds.py view --x-range 0.18 0.28 --y-range -0.12 0.12
python scripts/view_spawn_bounds.py save --x-range 0.18 0.28 --y-range -0.12 0.12
```

`save` stores these values under `spawn_bounds` in the scene JSON. Preview and collection use the same bounds and clearance checks. Existing fixed cubes must fit within the edited area. Older scene files still load, and saving them removes the legacy target-only limit.

### Edit the scene JSON directly

Use a list of cube names for randomized placement. This example activates a single red cube:

```json
{
  "target": "red",
  "cubes": ["red"],
  "seed": 42,
  "tray": [0.32, 0.15]
}
```

For fixed positions, map each cube name to its `[x, y]` coordinates and omit `seed`:

```json
{
  "target": "red",
  "cubes": {"red": [0.219, -0.07], "blue": [0.18, -0.11]},
  "tray": [0.32, 0.15]
}
```

The default cube-center bounds are **X 0.170 to 0.290 m** and **Y −0.130 to +0.130 m**. When the `tray` field is omitted, the tray center defaults to `[0.32, 0.125]`.

### Understand spawn sampling

Randomized scenes use **normal sampling** by default. Each axis is centered at the midpoint of its saved range, with a standard deviation of one-sixth of that range. Samples outside the saved bounds or inside a clearance area are rejected. The local plot at `data/spawn_distribution_300.png`, if present, illustrates this approach with 300 accepted samples.

For a quick comparison of uniform, normal, beta, stratified, and mixture sampling, see [spawn_sampling.txt](spawn_sampling.txt).

### Preview and save an evaluation grid

Open the grid in Isaac Sim before saving it:

```bash
python scripts/grid_spawner.py view
```

The default grid has **5 rows along Y and 5 columns along X**. The preview shows the cell boundaries and stays open until you close Isaac Sim.

Use the same grid options in both commands to save the layout you previewed:

```bash
python scripts/grid_spawner.py view --rows 4 --columns 6
python scripts/grid_spawner.py save --rows 4 --columns 6 --output grid_spawns.json
```

Both commands read `my_scene.json` by default and accept `--scene PATH` for another scene. Only `save` writes the JSON. The file contains grid edges, the tray position, and the target color. Every cell has one-based row and column IDs and its own `x_range` and `y_range` in meters. This includes cells that overlap the tray, so the rollout runner can generate positions and apply clearance checks at evaluation time.

## 2. Collect an episode

Collect one successful pick-and-place episode using the saved scene:

```bash
python -m data_collector.collector pick-and-place \
    --scene my_scene.json \
    --task-name "Pick up the red cube and place it in the box" \
    --episodes 1
```

If you change the target color, update `--task-name` to match. The collector uses the saved tray position as the drop-off target. Omit `--scene` to use a randomized four-cube scene with red as the target and seed 42.

Pass `--distribution uniform` to sample evenly across the bounds before clearance checks, or `--distribution normal` to explicitly select the default. Scenes with fixed cube coordinates use those coordinates. Each randomized recording saves the distribution in its metadata.

Increase `--episodes` for a larger batch. When you specify this option, the collector allows up to three attempts per requested success by default. Set `--max-attempts` to change the total limit. An attempt succeeds when the selected cube finishes inside the tray and the arm returns home.

### Find and inspect the recordings

Batches go to `data/DD_MM_YYYY_<successes>ep/`, using the local date and the actual number of successes. Repeated folder names get a suffix such as `_2`.

Collection keeps both successful and failed raw attempts by default. Use `--keep-failed` to select that explicitly, or `--discard-failed` to save only successful attempts. Saved folders are numbered consecutively from `episode_001`. If attempts 1 and 3 succeed and attempt 2 fails, discard mode saves two folders. Keep mode saves three, with the failed attempt marked in its `metadata.json`.

Failures count toward `--max-attempts` in both modes. Pass `--convert` to export the successful episodes at the end of collection if the LeRobot converter is set up.

If you have `ffplay` installed, you can play the raw front camera frames. Substitute your batch and episode folder, and use the FPS listed in the episode's `metadata.json`:

```bash
ffplay -framerate 30 -autoexit \
    'data/14_12_2026_50ep/episodes/episode_001/images/front/%06d.png'
```

Change `images/front` to `images/wrist` for the wrist camera.

### Append raw episodes to an existing batch

After reviewing your recordings, keep the desired episode folders in the old batch. Collect the new episodes into a separate batch, then pass the old batch first and the new batch second:

```bash
python scripts/append_episodes.py data/OLD_BATCH data/NEW_BATCH
```

Replace the placeholders with your actual batch folder names. The command copies successful recordings, assigns new episode folder numbers, and skips copies it has already appended. The source batch stays intact. Batch folder names reflect their original collection counts.

### Export a batch to LeRobot

Set up the converter once from the Isaac Sim Conda environment:

```bash
python -m venv --system-site-packages .venv/lerobot
.venv/lerobot/bin/python -m pip install 'lerobot[dataset]==0.7.1'
```

After appending, export the combined raw batch to a new directory. The converter skips failed attempts and rebuilds episode indices, metadata, and video files together:

```bash
batch=data/OLD_BATCH
.venv/lerobot/bin/python lerobot_tools/convert_to_lerobot.py \
    --output "$batch/lerobot_combined" \
    "$batch"/episodes/episode_*
```

Use a fresh output path for each rebuild. An earlier LeRobot export remains a snapshot of the raw batch at the time it was created.

## 3. Fine-tune SmolVLA

With the converter environment set up, install the training extra:

```bash
.venv/lerobot/bin/python -m pip install 'lerobot[dataset,smolvla]==0.7.1'
```

Run a one-step smoke test from the project root on a machine with CUDA available. Replace the batch path with your own export:

```bash
.venv/lerobot/bin/python lerobot_tools/train_smolvla.py data/14_12_2026_20ep \
    --output-dir outputs/train/so101-smoke --steps 1 --batch-size 1
```

The launcher accepts the batch folder or its `lerobot/` directory. LeRobot reads the dataset locally and downloads the pretrained `lerobot/smolvla_base` model on first use. The launcher maps `front` and `wrist` to the model's `camera1` and `camera2` inputs and saves checkpoints under the selected output directory. Hub uploads and Trackio are disabled.

For a longer run, choose a new output directory and omit `--steps` to use the default of 20,000. The default batch size is 4, and checkpoints are saved every 1,000 steps and at the end. Use `--dry-run` to inspect the generated command without starting training.

## Optional Hugging Face upload

To publish a formatted batch as a **new private dataset**, sign in with a write token and choose an unused repository name. Upload only the batch's `lerobot/` directory:

```bash
.venv/lerobot/bin/hf auth login
.venv/lerobot/bin/hf upload YOUR_USERNAME/so101-pick-place-batch \
    data/14_12_2026_50ep/lerobot . --repo-type dataset --private
```

Appending to an existing LeRobot dataset requires merging the episode indices, files, and metadata. A direct folder upload to an existing dataset can overwrite files because each local export starts at episode index zero. The current [upload script](lerobot_tools/upload_dataset.py) targets the earlier dataset layout and has no batch-append command.

## Project Structure

```text
robotics_smolvla/
├── data_collector/
│   ├── collector.py       # Collection CLI and batch loop
│   ├── simulator.py       # Isaac Sim wrapper
│   ├── controller.py      # IK and quintic motion profiles
│   ├── randomizer.py      # Cube placement and clearance checks
│   ├── recorder.py        # Raw episode recording
│   └── tasks/
│       └── pick_and_place/ # Task state machine and scene configuration
├── scripts/
│   ├── view_spawn_bounds.py  # Preview and save scene layouts
│   ├── grid_spawner.py       # Preview and save evaluation grid bounds
│   └── append_episodes.py     # Append successful raw recordings to a batch
├── lerobot_tools/
│   ├── convert_to_lerobot.py  # Export a raw batch to LeRobot
│   ├── validate_lerobot.py    # Inspect a local LeRobot dataset
│   ├── upload_dataset.py      # Upload a legacy dataset to the Hub
│   └── train_smolvla.py       # Fine-tune SmolVLA locally
├── my_scene.json              # Local pick-and-place scene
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

## Simulation Dependency

The project uses the following external simulation repository as a Git submodule:

[SO101 Tabletop Isaac Simulation](https://huggingface.co/spaces/lerobot/so101-tabletop-isaac)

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
- [x] Implement configurable cube scenes and randomization.
- [x] Implement batch collection with placement verification.
- [x] Implement local storage, validation, and LeRobot export.
- [ ] Add a command to append formatted batches to an existing Hub dataset.
- [x] Add a local SmolVLA fine-tuning command.
- [ ] Validate a full training run and evaluate the policy in simulation.

## Acknowledgments

- NVIDIA Isaac Sim
- Hugging Face LeRobot
- SO101 Tabletop Isaac Simulation

Third-party source code and assets remain subject to their respective licenses.
