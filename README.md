# Robotics SmolVLA

A robotics simulation and data collection project using the SO101 robotic arm, NVIDIA Isaac Sim, and the Hugging Face LeRobot ecosystem.

The workflow is to preview and save a tabletop layout, collect pick-and-place episodes, fine-tune SmolVLA on the exported dataset, then evaluate the learned policy in Isaac Sim.

## Workflow

1. [Preview and save a scene](#1-preview-and-save-a-scene), including cube spawn bounds, tray position and gripper TCP calibration.
2. [Collect expert demonstrations](#2-collect-an-episode) and export successful episodes to LeRobot v3.0.
3. [Fine-tune SmolVLA](#3-fine-tune-smolvla) or resume from a saved training checkpoint.
4. [Evaluate the policy](#4-run-a-single-smolvla-rollout) with individual rollouts and paired grid benchmarks.

## Setup

The project uses two Python environments. Set up `so101-isaac` first. If you only need simulation and data collection, you can stop after step 2.

| Environment | Use it for | How to run commands |
|---|---|---|
| `so101-isaac` | Scene setup, simulation and data collection | Activate the Conda environment and run `python` |
| `so101-lerobot` | Dataset export, SmolVLA training and evaluation | Run `.venv/so101-lerobot/bin/python` from the project root |

### 1. Install prerequisites and clone the repository

On Ubuntu, you’ll need a compatible NVIDIA GPU and driver, enough disk space for Isaac Sim and its dependencies, and Conda available in your shell. The installer creates the environment under `$HOME/miniconda3/envs`.

Install Git, Git LFS and the required system libraries, then clone the repository with its submodules.

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs libxt6 libopengl0 libglu1-mesa
git lfs install
git clone --recurse-submodules https://github.com/HAOLUU030/robotics_smolvla.git
cd robotics_smolvla
```

### 2. Set up `so101-isaac`

From the project root, run the installer and activate the Conda environment.

```bash
bash install.sh
conda activate "$HOME/miniconda3/envs/so101-isaac"
```

The installer creates `so101-isaac`, installs CUDA-enabled PyTorch and the simulation dependencies, then checks package compatibility and GPU access.

### 3. Set up `so101-lerobot`

Keep `so101-isaac` active and run the following commands from the project root. The `--system-site-packages` flag lets the LeRobot virtual environment inherit packages from `so101-isaac` so evaluation can run Isaac Sim and SmolVLA together.

For dataset export, create the virtual environment and install LeRobot with the dataset extra.

```bash
python -m venv --system-site-packages .venv/so101-lerobot
.venv/so101-lerobot/bin/python -m pip install 'lerobot[dataset]==0.7.1'
```

For SmolVLA training and evaluation, also install the SmolVLA extra.

```bash
.venv/so101-lerobot/bin/python -m pip install 'lerobot[dataset,smolvla]==0.7.1'
```

## 1. Preview and save a scene

Run the following commands from the project root with the Isaac Sim Conda environment active. Coordinates are tabletop **X Y in meters**.

| Command | What it does |
|---|---|
| `python scripts/view_spawn_bounds.py view` | Opens the saved layout in Isaac Sim and stays open until you close the window. |
| `python scripts/view_spawn_bounds.py view --show-home-clearance` | Overlays the nominal robot home clearance ring for visual inspection. |
| `python scripts/view_spawn_bounds.py view --show-tcp` | Shows a pink sphere at the gripper's tool center point (TCP), which follows the gripper as it moves. |
| `python scripts/view_spawn_bounds.py view --tcp 0 0.015 0.02` | Previews a custom TCP offset in the gripper frame. Move `TcpMarker` in the Stage and click **Save TCP point** to save the calibration to the scene. |
| `python scripts/view_spawn_bounds.py save --tcp 0 0.015 0.02` | Saves the TCP offset directly to the scene JSON, for subsequent scene previews and episode collection. |
| `python scripts/view_spawn_bounds.py view --tray 0.32 0.15` | Previews a different tray position for this session. |
| `python scripts/view_spawn_bounds.py save --tray 0.32 0.15` | Saves the tray position to `my_scene.json` and preserves the cube settings and seed. |

Use `--scene PATH` with either command to select another scene file. Use `--cube X Y` to place just the scene's target cube at a fixed position. In the viewport, the blue rectangle shows the shared spawn area for every cube.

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

The default cube-center bounds are **X 0.170 to 0.250 m** and **Y −0.130 to +0.130 m**. When the `tray` field is omitted, the tray center defaults to `[0.32, 0.125]`.

The current `my_scene.json` activates only the red cube, sets the tray center to `[0.15, 0.20]`, uses X `[0.13, 0.28]` and Y `[-0.13, 0.20]`, and stores `tcp_offset: [0.0, 0.015, 0.025]`. The optional `tcp_offset` field contains three finite coordinates in meters relative to the gripper frame. Scenes without it use `[0.0, 0.015, 0.02]` from `core/config.py`. Collection and single-rollout evaluation apply the scene calibration during initialization. Preview the saved layout before collecting a batch.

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

Both commands read `my_scene.json` by default and accept `--scene PATH` for another scene. Only `save` writes the JSON. The file contains grid edges, the tray position, and the target color. Every cell has one-based row and column IDs and its own `x_range` and `y_range` in meters. This includes cells that overlap the tray, so the benchmark runner can generate positions and apply clearance checks at evaluation time. The existing `grid_spawns.json` is a 5-row × 3-column snapshot with Y bounds `[-0.12, 0.20]`. Regenerate it after adjusting the scene when you want the grid to match the new bounds.


Grid cell numbers are **1-indexed**. Row 1 starts at the minimum Y coordinate and column 1 starts at the minimum X coordinate. Rows increase along +Y and columns increase along +X.

For the saved 5-row × 3-column grid, each entry below is `(row, column)`.

```text
          +Y
           ^
Row 5    (5,1)  (5,2)  (5,3)
Row 4    (4,1)  (4,2)  (4,3)
Row 3    (3,1)  (3,2)  (3,3)
Row 2    (2,1)  (2,2)  (2,3)
Row 1    (1,1)  (1,2)  (1,3)  --> +X
         min X
```

Cell `(1, 1)` is at the minimum-X, minimum-Y corner of the spawn bounds. The diagram uses world coordinates.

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

To collect additional demonstrations in a specific evaluation cell, use its one-based row and column from the saved grid:

```bash
python -m data_collector.collector --scene my_scene.json --grid grid_spawns.json --target-cell 2 3 --episodes 20
```

The target is sampled uniformly within that cell on each attempt, subject to clearance checks. Other cubes retain their scene settings and sampling distribution. Use the same grid as your evaluation, and ensure the selected cell fits within the scene bounds. `--target-cell` and `--target-position` are mutually exclusive. The rollout command also accepts `--target-cell` and `--grid`.

Increase `--episodes` for a larger batch. When you specify this option, the collector allows up to three attempts per requested success by default. Set `--max-attempts` to change the total limit. A bare run without `--episodes` defaults to one attempt. An attempt succeeds when the selected cube finishes inside the tray and the arm returns home.

### Expert pick-and-place sequence

The scripted expert uses inverse kinematics (IK) to generate joint targets for the gripper's tool center point (TCP). The same scene initialization is used for collection and policy rollout.

| Phase | Movement |
|---|---|
| Home | Move the arm to its home pose before spawning cubes. Check for overlap with the robot at home. |
| Approach | Move along one continuous IK trajectory to 55–70 mm above the cube center depending on its distance from the robot base, opening and orienting the gripper during the movement. |
| Descend | Move vertically to 10 mm above the cube center. |
| Grasp | Close the gripper around the cube. |
| Lift | Raise the cube, retracting toward the base when the arm is extended. Check the actual cube bottom clearance and attempt recovery if needed. |
| Transfer | Move continuously toward a point above the tray center, gaining measured rim clearance before crossing. Begin descent within 10 mm of the tray center once the cube footprint is safely inside and the rise has finished. Abort if the cube leaves the safe interior during descent. |
| Release | Open the gripper partially to drop the cube just above the tray floor. |
| Retreat | Lift the open gripper vertically until its tips clear the rim, then return home and verify placement. |

### Motion settings

Task-specific settings are in [`data_collector/tasks/pick_and_place/config.py`](data_collector/tasks/pick_and_place/config.py). Heights and distances are in meters in the code.

| Setting | Current value | Purpose |
|---|---:|---|
| `APPROACH_HEIGHT` | 0.07 | Maximum approach TCP height above the cube center. |
| `MIN_APPROACH_HEIGHT` | 0.055 | Minimum approach TCP height above the cube center. |
| `APPROACH_HEIGHT_START_RADIUS` | 0.265 | Begin lowering the approach height and increasing approach tolerances beyond this horizontal cube distance from the robot base. |
| `APPROACH_POSITION_TOLERANCE` | 0.007 | Approach position tolerance at close distances. |
| `MAX_APPROACH_POSITION_TOLERANCE` | 0.010 | Maximum approach position tolerance at full extension. |
| `MAX_APPROACH_ORIENTATION_TOLERANCE` | 15 degrees | Maximum approach orientation tolerance at full extension. |
| `APPROACH_HEIGHT_END_RADIUS` | 0.32 | End radius for normalized approach distance. |
| `APPROACH_HEIGHT_REDUCTION_RATE` | 1.1 | Initial multiplier for the rate of approach height reduction. |
| `APPROACH_HEIGHT_REDUCTION_ACCELERATION` | 0.5 | Additional reduction multiplier proportional to normalized approach distance. |
| `GRASP_HEIGHT` | 0.01 | Grasp TCP height above the cube center. |
| `LIFT_RETRACTION_START_RADIUS` | 0.18 | Begin inward retraction beyond this distance from the robot base. |
| `LIFT_RETRACTION_FULL_RADIUS` | 0.26 | Reach maximum retraction at this distance. |
| `LIFT_RETRACTION_RATE` | 0.5 | Initial multiplier for inward retraction. |
| `LIFT_RETRACTION_ACCELERATION` | 0.5 | Additional retraction multiplier proportional to normalized base distance. |
| `MAX_LIFT_RETRACTION` | 0.04 | Maximum inward movement during the initial lift. |
| `LIFT_CLEARANCE_TARGET` | 0.05 | Desired cube-bottom height above the table. |
| `MIN_CUBE_TABLE_CLEARANCE` | 0.04 | Minimum measured cube-bottom height required before moving toward the tray. |
| `LIFT_RECOVERY_ATTEMPTS` | 2 | Maximum additional lift attempts when the initial lift reaches its TCP target but cube clearance is insufficient. |
| `LIFT_RECOVERY_MAX_RETRACTION` | 0.02 | Maximum inward retraction per recovery attempt. |
| `TRAY_RIM_CLEARANCE` | 0.006 | Required clearance above the tray rim during crossing. |
| `TRAY_TRANSFER_MARGIN` | 0.015 | Extra transfer clearance for tracking error. |
| `TRAY_DESCENT_START_RADIUS` | 0.010 | Maximum cube XY distance from tray center to start descent. |
| `RELEASE_CUBE_CLEARANCE` | 0.005 | Desired gap between the cube bottom and tray floor at release. |
| `RELEASE_GRIPPER_OPEN` | 40 degrees | Partial opening for release. |
| `RETREAT_LIFT_HEIGHT` | 0.04 | Minimum vertical TCP movement before returning home. |

Shared IK settings are in [`core/config.py`](core/config.py). Cartesian movements use a default position tolerance of 5 mm and orientation tolerance of 10 degrees. Approach tolerances increase linearly from 7 to 10 mm and 10 to 15 degrees over the horizontal base distance range 0.265 to 0.32 m. All movements require TCP speed at or below 10 mm/s for three consecutive steps. The simulation runs at 30 control steps per second. Increased joint damping and smooth trajectory progression help reduce shaking at phase transitions.

### Debug failed placements

Use a fixed target position to reproduce a difficult spawn, and enable approach-to-descent logging:

```bash
python -m data_collector.collector --scene my_scene.json \
    --target-position 0.279 0.0 --episodes 1 --max-attempts 1 \
    --log-grasp-handoff
```

The log includes TCP tracking error, velocity, and cube displacement during approach. Failed attempts also record the failure reason and requested and settled cube positions in `metadata.json`. The rectangular spawn bounds define candidate positions, and successful IK and collision-free placement still depend on the actual robot workspace. Earlier physics tests found successful close, middle, and far-center placements and approach timeouts at some far positive-Y positions. Recheck these positions after changes to the scene or motion settings.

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

Each raw episode contains:

| File | Contents |
|---|---|
| `metadata.json` | Task instruction, seeds, spawn positions, FPS, outcome and failure reason when available. |
| `states.npy` | Measured six-joint observations, including the initial observation. |
| `actions.npy` | Six absolute joint targets per control step. |
| `observation_timestamps.npy`, `action_timestamps.npy` | Simulation-relative timestamps. |
| `wall_clock_observation_timestamps.npy` | Elapsed real time for diagnostics. |
| `done_flags.npy` | Terminal flags aligned with actions. |
| `images/front/`, `images/wrist/` | Numbered PNG observations from both cameras. |

An episode with N actions has N+1 observations. LeRobot export pairs observation t with action t and saves N training frames.

### Append raw episodes to an existing batch

After reviewing your recordings, keep the desired episode folders in the old batch. Collect the new episodes into a separate batch, then pass the old batch first and the new batch second:

```bash
python scripts/append_episodes.py data/OLD_BATCH data/NEW_BATCH
```

Replace the placeholders with your actual batch folder names. The command copies successful recordings, assigns new episode folder numbers, and skips copies it has already appended. The source batch stays intact. Batch folder names reflect their original collection counts.

### Export a batch to LeRobot

Install the dataset extra as described in [Setup step 3](#3-set-up-so101-lerobot).

For a regular raw batch, export to its `lerobot/` directory. Replace `OLD_BATCH` with the actual directory name:

```bash
batch=data/OLD_BATCH
.venv/so101-lerobot/bin/python lerobot_tools/convert_to_lerobot.py \
    --output "$batch/lerobot" \
    "$batch"/episodes/episode_*
```

Alternatively, collect with `--convert` to automatically create this export. Use `--lerobot-python PATH` if the converter interpreter is installed elsewhere. The exporter checks action/state alignment, frame counts, camera video counts and LeRobot v3.0 metadata.

After appending, export the combined raw batch to a new directory. The converter skips failed attempts and rebuilds episode indices, metadata, and video files together:

```bash
batch=data/OLD_BATCH
.venv/so101-lerobot/bin/python lerobot_tools/convert_to_lerobot.py \
    --output "$batch/lerobot_combined" \
    "$batch"/episodes/episode_*
```

Use a fresh output path for each rebuild. An earlier LeRobot export remains a snapshot of the raw batch at the time it was created.

## 3. Fine-tune SmolVLA

Install the SmolVLA extra as described in [Setup step 3](#3-set-up-so101-lerobot).

Run a one-step smoke test from the project root on a machine with CUDA available. Replace the batch path with your own export:

```bash
.venv/so101-lerobot/bin/python lerobot_tools/train_smolvla.py data/14_12_2026_20ep \
    --output-dir outputs/train/so101-smoke --steps 1 --batch-size 1
```

The launcher accepts the batch folder or the directory containing the LeRobot export directly (including `lerobot_combined/`). LeRobot reads the dataset locally and downloads the pretrained `lerobot/smolvla_base` model on first use. The launcher maps `front` and `wrist` to the model's `camera1` and `camera2` inputs and saves checkpoints under the selected output directory. Hub uploads and Trackio are disabled.

For a longer run, choose a new output directory and omit `--steps` to use the default of 20,000. The default batch size is 4, and checkpoints are saved every 1,000 steps and at the end. Use `--dry-run` to inspect the generated command without starting training.

### Resume training with learning rate warmup

The 50-episode uniform dataset contains 28,325 frames. At batch size 4, approximately one epoch takes 7,082 training steps. Resume the 20,000-step checkpoint and continue to 70,820 total steps (10 epochs):

```bash
set -o pipefail
.venv/so101-lerobot/bin/python -u -m lerobot_tools.resume_smolvla \
    --config_path=outputs/train/so101_50_ep_uniform/checkpoints/020000/pretrained_model/train_config.json \
    --resume=true \
    --steps=70820 \
    --scheduler.type=resume_cosine \
    --scheduler.resume_step=20000 \
    --scheduler.num_warmup_steps=2000 \
    --scheduler.num_decay_steps=70820 \
    --scheduler.start_lr=2.5e-6 \
    --scheduler.peak_lr=5e-5 \
    --log_freq=100 \
    2>&1 | tee -a outputs/train/so101_50_ep_uniform/training_resume.log
```

The resume launcher registers the `resume_cosine` scheduler and uses LeRobot to restore the model, optimizer, and scheduler state. The learning rate increases linearly from `2.5e-6` at step 20,000 to `5e-5` at step 22,000, then follows cosine decay to `2.5e-6` at step 70,820. The run appends console output, including loss and learning rate every 100 steps, to `training_resume.log` in the training output directory.

If this resumed run is interrupted, use the same module and point `--config_path` at its latest checkpoint's `train_config.json`. Keep the original warmup start step and schedule settings to continue along the saved learning rate curve.

The local run reached step **70,820**, with its final model saved under `outputs/train/so101_50_ep_uniform/checkpoints/070820/pretrained_model`. Its `last` checkpoint points to step 70,820. The training input was `data/training/lerobot` (50 episodes, 28,325 frames at 30 FPS).

## 4. Run a single SmolVLA rollout

Use the `.venv/so101-lerobot` environment with the SmolVLA extra installed. It inherits the Isaac Sim dependencies from the Conda environment used to create it.

To evaluate the original pretrained SmolVLA weights before fine-tuning, run:

```bash
.venv/so101-lerobot/bin/python -m evaluation.rollout lerobot/smolvla_base \
    --scene my_scene.json \
    --target-position 0.26 -0.0953 \
    --task-name "Pick up the red cube and place it in the box" \
    --record-dir outputs/rollouts/smolvla-base/episodes
```

The base model is downloaded from Hugging Face on first use, along with its original normalization statistics. The simulator provides the front and wrist images; SmolVLA supports missing camera inputs. Zero-shot performance will depend on how closely the simulation matches the model's pretraining data.

To evaluate a fine-tuned checkpoint, run:

```bash
.venv/so101-lerobot/bin/python -m evaluation.rollout \
    outputs/train/so101-smoke/checkpoints/last/pretrained_model \
    --scene my_scene.json \
    --task-name "Pick up the red cube and place it in the box" \
    --record-dir outputs/rollouts/so101-smoke/episodes
```

Replace the checkpoint path and task instruction with those used for your training run. The rollout loads the checkpoint's saved preprocessing and postprocessing pipelines and uses the front and wrist camera frames and six measured joint values to predict absolute joint targets. It uses the same home-before-spawn initialization as expert collection, then runs the policy at 30 simulation steps per second.

- **`--max-steps 900`** sets the default 30-second simulation-time limit.
- **`--ema-alpha 0.7`** smooths the five arm joint commands using an exponential moving average. The default `1.0` disables smoothing. The gripper command and first arm command of each episode pass through without smoothing.
- **`--target-position X Y`** fixes the target cube's spawn position in meters.
- **`--spawn-seed`**, **`--simulator-seed`**, and **`--policy-seed`** control the starting scene, robot reset, and policy sampling.
- **`--distribution uniform`** selects uniform sampling for randomized rollout scenes. Normal sampling is the default.
- **`--require-home`** also requires the arm to return to its home configuration before reporting success.
- **`--record-dir`** saves the raw rollout, including failures. Omitting it runs evaluation without saving frames.

A placement is confirmed when the cube is inside the tray, near its floor, and separated from the gripper for ten consecutive control steps. Use `--success-hold-steps` to adjust that interval. The command prints the placement result, whether the arm returned home, the number of executed steps, and any failure reason. Each trial uses the saved scene directly without creating a LeRobot dataset.

### Run a paired grid benchmark

Compare checkpoints on the same stratified spawn positions, with two maximin-sampled spawns per valid cell:

```bash
.venv/so101-lerobot/bin/python -m evaluation.benchmark \
    outputs/train/so101_50_ep_uniform/checkpoints/015000/pretrained_model \
    outputs/train/so101_50_ep_uniform/checkpoints/020000/pretrained_model \
    --grid grid_spawns.json --rows 5 --columns 3 --spawns-per-cell 2 \
    --output-dir outputs/benchmark/15k-vs-20k
```

The grid JSON supplies the target cube, tray position, and outer spawn bounds. The grid format currently omits TCP calibration, so benchmarks use the default offset in `core/config.py`. Single rollouts use their scene-specific calibration. Omit `--rows` and `--columns` to use the saved cells, or override either dimension to repartition the bounds. The benchmark checks tray clearance and robot overlap at home before loading the policies, then runs each checkpoint at the same fixed positions with the same simulator and policy seeds. Cells with no valid sampled position are listed in the manifest. `--spawn-seed` controls the shared sampling plan (default 100). The rollout options `--max-steps`, `--success-hold-steps`, and `--require-home` apply to all checkpoints.

Maximin sampling generates 2,000 uniform random candidates per cell and filters them by tray clearance. It selects a random collision-free starting position, then repeatedly selects the collision-free candidate farthest from its nearest previously selected position in that cell. This improves spatial coverage and reduces clustering. Robot overlap is checked before accepting each selected candidate. Set `--spawns-per-cell 10` for ten positions per valid cell (140 trials per checkpoint on the saved grid if 14 cells are valid). Identical grid settings and spawn seeds reproduce the sampling plan when robot overlap checks are identical.

Use `--ema-alpha` to apply the same smoothing strength to all checkpoints in a benchmark. To compare smoothing strengths, run separate benchmarks with identical seeds and grid settings. Use a fresh output directory for each benchmark. `manifest.json` records the shared trial plan, skipped cells, and EMA alpha, `trials.csv` records individual outcomes and joint velocity/acceleration RMS, and `summary.csv` aggregates success rates by checkpoint and cell along with successful-trial mean duration and arm acceleration RMS. Rollouts record the executed joint commands, measured joint states, and camera frames. Arm smoothness aggregates the five arm joints, excluding the gripper. Compare the summary after all checkpoints have completed their planned trials.

### Recorded evaluation results

The local `outputs/benchmark/15k-vs-20k/summary.csv` records the following comparison on the same 28 starting positions across 14 valid grid cells, using the previous uniform random sampler. The 900-step limit was used, with 10 consecutive successful placement steps and optional homing disabled.

| Checkpoint | Successful trials | Success rate | Mean successful duration |
|---|---:|---:|---:|
| 15,000 | 23/28 | 82.1% | 17.23 s |
| 20,000 | 20/28 | 71.4% | 16.00 s |

The final 70,820-step checkpoint also has a recorded successful single rollout at X `0.2461`, Y `0.0148` in 475 control steps (15.83 s). These results describe the saved local runs. A paired benchmark of the final checkpoint under the current scene and calibration remains pending. Generated training and evaluation outputs are local artifacts excluded from Git.

## Optional Hugging Face upload

To publish a formatted batch as a **new private dataset**, sign in with a write token and choose an unused repository name. Upload only the batch's `lerobot/` directory:

```bash
.venv/so101-lerobot/bin/hf auth login
.venv/so101-lerobot/bin/hf upload YOUR_USERNAME/so101-pick-place-batch \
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
│   ├── validate_lerobot.py    # Inspect the legacy local LeRobot dataset
│   ├── upload_dataset.py      # Upload a legacy dataset to the Hub
│   ├── train_smolvla.py       # Fine-tune SmolVLA locally
│   ├── resume_smolvla.py      # Resume training with a custom LR schedule
│   └── inference.py          # Load a checkpoint and generate actions
├── evaluation/
│   ├── rollout.py            # Single-episode policy evaluation
│   └── benchmark.py          # Paired stratified checkpoint evaluation
├── grid_spawns.json           # Saved evaluation grid
├── spawn_sampling.txt         # Sampling distribution notes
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
- [x] Implement multi-trial grid benchmark and aggregate success rates by cell.
- [x] Configure and save gripper TCP calibration per scene.
- [x] Resume training with learning rate warmup and cosine decay.
- [x] Complete a 70,820-step training run and verify a successful single rollout.
- [ ] Benchmark the final checkpoint under the current scene and calibration.

## Acknowledgments

- NVIDIA Isaac Sim
- Hugging Face LeRobot
- SO101 Tabletop Isaac Simulation

Third-party source code and assets remain subject to their respective licenses.
