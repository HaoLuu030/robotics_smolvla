# Robotics SmolVLA

A robotics simulation and data collection project using the SO101 robotic arm, NVIDIA Isaac Sim, and the Hugging Face LeRobot ecosystem.

The workflow is to preview and save a tabletop layout, collect pick-and-place episodes, fine-tune SmolVLA on the exported dataset, then evaluate the learned policy in Isaac Sim.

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

The ring marks a reserved area near the arm's starting pose. Its radius includes the cube's footprint, so the line represents the limit for cube centers. The switch changes only the preview. The current sampler checks clearance around the tray and between cubes. Collection and rollout also test the requested cube positions against the arm's actual home pose before spawning. See [the randomizer](core/randomizer.py).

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

The checked-in `my_scene.json` currently activates only the red cube, sets the tray center to `[0.15, 0.20]`, and uses X `[0.13, 0.28]` and Y `[-0.12, 0.20]`. Preview the saved layout before collecting a batch.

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

Both commands read `my_scene.json` by default and accept `--scene PATH` for another scene. Only `save` writes the JSON. The file contains grid edges, the tray position, and the target color. Every cell has one-based row and column IDs and its own `x_range` and `y_range` in meters. This includes cells that overlap the tray, so a future benchmark runner can generate positions and apply clearance checks at evaluation time.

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

To collect at a specific target cube position, pass its X and Y coordinates in meters:

```bash
python -m data_collector.collector --scene my_scene.json --target-position 0.22 0.0 --episodes 1
```

The target uses this position for every attempt. Other active cubes retain their scene settings, including the selected `--distribution` for randomized cubes. The position must satisfy the scene's spawn bounds and clearance checks. Omit `--target-position` to resume ordinary scene sampling.

Increase `--episodes` for a larger batch. When you specify this option, the collector allows up to three attempts per requested success by default. Set `--max-attempts` to change the total limit. An attempt succeeds when the selected cube finishes inside the tray and the arm returns home.

### Expert pick-and-place sequence

The scripted expert uses inverse kinematics (IK) to generate joint targets for the gripper's tool center point (TCP). The same scene initialization is used for collection and policy rollout.

| Phase | Movement |
|---|---|
| Home | Move the arm to its home pose before spawning cubes. Check for overlap with the robot at home. |
| Approach | Move along one continuous IK trajectory to 70 mm above the cube center, opening and orienting the gripper during the movement. |
| Descend | Move vertically to 10 mm above the cube center. |
| Grasp | Close the gripper around the cube. |
| Lift | Raise the cube, retracting toward the base when the arm is extended. Check the actual cube bottom clearance and attempt recovery if needed. |
| Pre-tray | Move to a point outside the tray while gaining enough height to clear its rim. |
| Transfer | Follow a continuous diagonal path toward the tray center. Limit descent while any part of the cube is outside the safe interior. |
| Release | Open the gripper partially to drop the cube just above the tray floor. |
| Retreat | Lift the open gripper vertically until its tips clear the rim, then return home and verify placement. |

### Motion settings

Task-specific settings are in [`data_collector/tasks/pick_and_place/config.py`](data_collector/tasks/pick_and_place/config.py). Heights and distances are in meters in the code.

| Setting | Current value | Purpose |
|---|---:|---|
| `APPROACH_HEIGHT` | 0.07 | Approach TCP height above the cube center. |
| `GRASP_HEIGHT` | 0.01 | Grasp TCP height above the cube center. |
| `LIFT_RETRACTION_START_RADIUS` | 0.18 | Begin inward retraction beyond this distance from the robot base. |
| `LIFT_RETRACTION_FULL_RADIUS` | 0.26 | Reach maximum retraction at this distance. |
| `MAX_LIFT_RETRACTION` | 0.04 | Maximum inward movement during the initial lift. |
| `LIFT_CLEARANCE_TARGET` | 0.05 | Desired cube-bottom height above the table. |
| `MIN_CUBE_TABLE_CLEARANCE` | 0.04 | Minimum measured cube-bottom height required before moving toward the tray. |
| `LIFT_RECOVERY_ATTEMPTS` | 2 | Maximum additional lift attempts when the initial lift reaches its TCP target but cube clearance is insufficient. |
| `LIFT_RECOVERY_MAX_RETRACTION` | 0.02 | Maximum inward retraction per recovery attempt. |
| `TRAY_RIM_CLEARANCE` | 0.006 | Required clearance above the tray rim during crossing. |
| `TRAY_TRANSFER_MARGIN` | 0.015 | Extra pre-tray clearance for tracking error. |
| `RELEASE_CUBE_CLEARANCE` | 0.005 | Desired gap between the cube bottom and tray floor at release. |
| `RELEASE_GRIPPER_OPEN` | 30 degrees | Partial opening for release. |
| `RETREAT_LIFT_HEIGHT` | 0.04 | Minimum vertical TCP movement before returning home. |

Shared IK settings are in [`core/config.py`](core/config.py). Cartesian movements must reach a position error below 5 mm and orientation error below 10 degrees, with TCP speed at or below 10 mm/s for three consecutive steps. The simulation runs at 30 control steps per second. Increased joint damping and smooth trajectory progression help reduce shaking at phase transitions.

### Debug failed placements

Use a fixed target position to reproduce a difficult spawn, and enable approach-to-descent logging:

```bash
python -m data_collector.collector --scene my_scene.json \
    --target-position 0.279 0.0 --episodes 1 --max-attempts 1 \
    --log-grasp-handoff
```

The log includes TCP tracking error, velocity, and cube displacement during approach. Failed attempts also record the failure reason and requested and settled cube positions in `metadata.json`. The rectangular spawn bounds define candidate positions, and successful IK and collision-free placement still depend on the actual robot workspace. During recent physics tests, close, middle, and far-center positions completed successfully, while some far positive-Y positions timed out during approach.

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

## 4. Run a single SmolVLA rollout

Use the `.venv/lerobot` environment with the SmolVLA extra installed. It inherits the Isaac Sim dependencies from the Conda environment used to create it.

To evaluate the original pretrained SmolVLA weights before fine-tuning, run:

```bash
.venv/lerobot/bin/python -m evaluation.rollout lerobot/smolvla_base \
    --scene my_scene.json \
    --target-position 0.26 -0.0953 \
    --task-name "Pick up the red cube and place it in the box" \
    --record-dir outputs/rollouts/smolvla-base/episodes
```

The base model is downloaded from Hugging Face on first use, along with its original normalization statistics. The simulator provides the front and wrist images; SmolVLA supports missing camera inputs. Zero-shot performance will depend on how closely the simulation matches the model's pretraining data.

To evaluate a fine-tuned checkpoint, run:

```bash
.venv/lerobot/bin/python -m evaluation.rollout \
    outputs/train/so101-smoke/checkpoints/last/pretrained_model \
    --scene my_scene.json \
    --task-name "Pick up the red cube and place it in the box" \
    --record-dir outputs/rollouts/so101-smoke/episodes
```

Replace the checkpoint path and task instruction with those used for your training run. The rollout loads the checkpoint's saved preprocessing and postprocessing pipelines and uses the front and wrist camera frames and six measured joint values to predict absolute joint targets. It uses the same home-before-spawn initialization as expert collection, then runs the policy at 30 simulation steps per second.

- **`--max-steps 900`** sets the default 30-second simulation-time limit.
- **`--target-position X Y`** fixes the target cube's spawn position in meters.
- **`--spawn-seed`**, **`--simulator-seed`**, and **`--policy-seed`** control the starting scene, robot reset, and policy sampling.
- **`--distribution uniform`** selects uniform sampling for randomized rollout scenes. Normal sampling is the default.
- **`--require-home`** also requires the arm to return to its home configuration before reporting success.
- **`--record-dir`** saves the raw rollout, including failures. Omitting it runs evaluation without saving frames.

A placement is confirmed when the cube is inside the tray, near its floor, and separated from the gripper for ten consecutive control steps. Use `--success-hold-steps` to adjust that interval. The command prints the placement result, whether the arm returned home, the number of executed steps, and any failure reason. Each trial uses the saved scene directly without creating a LeRobot dataset.

Use `scripts/grid_spawner.py` to prepare evaluation cell bounds for a future multi-trial benchmark.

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
├── core/
│   ├── config.py          # Shared robot and workspace settings
│   ├── simulator.py       # Isaac Sim wrapper
│   ├── scene.py           # Scene configuration and cube positions
│   ├── randomizer.py      # Cube placement and clearance checks
│   ├── episode.py         # Home-before-spawn initialization
│   ├── motion.py          # Shared homing and settling routines
│   └── recorder.py        # Raw episode recording
├── data_collector/
│   ├── collector.py       # Collection CLI and batch loop
│   ├── controller.py      # Scripted expert IK controller
│   └── tasks/
│       └── pick_and_place/ # Expert state machine and motion settings
├── scripts/
│   ├── view_spawn_bounds.py  # Preview and save scene layouts
│   ├── grid_spawner.py       # Preview and save evaluation grid bounds
│   └── append_episodes.py     # Append successful raw recordings to a batch
├── lerobot_tools/
│   ├── convert_to_lerobot.py  # Export a raw batch to LeRobot
│   ├── validate_lerobot.py    # Inspect a local LeRobot dataset
│   ├── upload_dataset.py      # Upload a legacy dataset to the Hub
│   ├── train_smolvla.py       # Fine-tune SmolVLA locally
│   └── inference.py          # Load a checkpoint and generate actions
├── evaluation/
│   └── rollout.py            # Single-episode policy evaluation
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
- [x] Support fixed target positions and normal or uniform cube spawning.
- [x] Implement adaptive lift, lift recovery, tray-rim-aware transfer, and vertical retreat.
- [x] Implement local storage, validation, and LeRobot export.
- [ ] Add a command to append formatted batches to an existing Hub dataset.
- [x] Add a local SmolVLA fine-tuning command.
- [x] Share scene initialization between expert collection and single-episode inference.
- [x] Preview and save configurable evaluation grid bounds.
- [ ] Implement multi-trial grid benchmark and aggregate success rates by cell.
- [ ] Validate a full training run and evaluate the policy in simulation.

## Acknowledgments

- NVIDIA Isaac Sim
- Hugging Face LeRobot
- SO101 Tabletop Isaac Simulation

Third-party source code and assets remain subject to their respective licenses.
