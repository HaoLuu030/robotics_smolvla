# SO101 End-to-End Robot Learning Pipeline

This pipeline lets you train and evaluate LeRobot policies for the SO101 robotic arm in NVIDIA Isaac Sim. You can choose a compatible pretrained policy and extend the pipeline by registering new tabletop tasks.

The walkthrough uses SmolVLA and a single pick-and-place task as examples. You'll set up a tabletop scene, collect expert demonstrations, export them as a LeRobot dataset, then fine-tune and evaluate the policy.

## Workflow

1. [Preview and save a scene](#1-preview-and-save-a-scene), including cube spawn bounds, tray position, and gripper TCP calibration.
2. [Collect expert demonstrations](#2-collect-your-first-dataset) and export successful episodes to LeRobot v3.0.
3. [Fine-tune a LeRobot policy](#3-fine-tune-a-lerobot-policy) or resume from a saved training checkpoint.
4. [Evaluate your policy](#4-evaluate-your-policy) with individual rollouts and paired grid benchmarks.

## Setup

The project uses two Python environments. Set up `so101-isaac` first. If you only need simulation and data collection, you can stop after step 2.

| Environment | Use it for | How to run commands |
|---|---|---|
| `so101-isaac` | Scene setup, simulation, and data collection | Activate the Conda environment and run `python` |
| `so101-lerobot` | Dataset export, SmolVLA training, and evaluation | Run `.venv/so101-lerobot/bin/python` from the project root |

### 1. Install prerequisites and clone the repository

On Ubuntu, you’ll need a compatible NVIDIA GPU and driver, enough disk space for Isaac Sim and its dependencies, and Conda available in your shell. The installer creates the environment under `$HOME/miniconda3/envs`.

Install Git, Git LFS, and the required system libraries, then clone the repository with its submodules.

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs libxt6 libopengl0 libglu1-mesa
git lfs install
git clone --recurse-submodules https://github.com/HAOLUU030/so101-robot-learning.git
cd so101-robot-learning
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

Run these commands from the project root with `so101-isaac` active. Close Isaac Sim after each preview.

### Preview a scene

**Generic scene**

Open the layout in `scenes/template.json`.

```bash
python scripts/scene.py view
```

**Task scene**

Preview single pick and place. The legend shows the task, target cube, spawn bounds, TCP offset, and tray center. The first preview uses the template and the task defaults. Once you save, subsequent previews use the saved task scene.

```bash
python scripts/scene.py view --task single-pick-and-place
```

### Edit a scene

Use `--help` to see the available edits. Include `--task` to see options specific to that task.

```bash
python scripts/scene.py view --help
python scripts/scene.py view --task single-pick-and-place --help
```

Add the options you want to `view` and preview the changes in Isaac Sim.

### Save the scene

Once you’re happy with the preview, replace `view` with `save` and repeat the edits you want to keep. For example, to save a single pick-and-place scene with a green cube:

```bash
python scripts/scene.py save --task single-pick-and-place --target green
```

- `--task single-pick-and-place` saves the layout and task settings to `scenes/single-pick-and-place.json`. The collector, rollout, and benchmark use this file by default.
- `--target green` selects green as the only cube to spawn and pick.

To start fresh, add `--scene scenes/template.json` to the task command. With `--task`, the save destination is still the named task scene. Use `--output PATH` to save a separate copy. Run `python scripts/scene.py save` without a task or input path to update the template.

## 2. Collect your first dataset

Run these commands from the project root with `so101-isaac` active.

First, save a single pick-and-place scene with the red cube as the target.

```bash
python scripts/scene.py save --task single-pick-and-place --target red
```

Then collect 50 successful episodes using the settings in `scenes/single-pick-and-place.json`.

If you stopped after setup step 2, omit `--convert` and remove the trailing `\` from the `--task-description` line. To export the recordings to LeRobot, complete setup step 3 and keep `--convert`.

```bash
python -m data_collector.collector --task single-pick-and-place --episodes 50 \
  --task-description "Pick up the red cube and place it in the tray." \
  --convert
```

By default, the collector allows up to three attempts per requested episode and saves both successful and failed attempts. Add `--discard-failed` to keep only successful recordings.

`--task-description` sets the instruction saved with each recording. If you omit it, the collector uses “Pick up the selected cube and place it in the box.”

To explore other collection options, run the following command.

```bash
python -m data_collector.collector --help
```

### Task implementations

- [Single pick and place](tasks/single_pick_and_place/README.md)

### Where the collector saves each batch

The collector creates a batch under `data/<task>/` using the registered name you pass to `--task`. For example, a run on 20 December 2026 that collected 50 successful episodes with `--convert` would produce this structure.

```text
data/
└── single-pick-and-place/
    └── 20_12_2026_50ep/
        ├── episodes/    # Raw recordings
        └── lerobot/     # LeRobot export of successful episodes
```

The batch name includes the collection date and the **actual number of successful episodes**. If the folder already exists, the collector adds a suffix such as `_2`. Without `--convert`, the batch contains only `episodes/`.

For training, pass the batch folder or its `lerobot/` directory. You can also train from or append to older batches stored directly under `data/`.

### Find and inspect recordings

Raw recordings are numbered from `episode_001` inside `episodes/`. Open an episode’s `metadata.json` to check the outcome, failure reason, spawn positions, and frame rate. To play the front camera recording, substitute your batch, episode, and frame rate in the command below.

```bash
ffplay -framerate 30 -autoexit \
  'data/single-pick-and-place/20_12_2026_50ep/episodes/episode_001/images/front/%06d.png'
```

For the wrist camera, replace `images/front` with `images/wrist`.

`states.npy` contains measured joint positions, and `actions.npy` contains the commanded joint targets. There’s one extra observation at the start of each episode. LeRobot pairs each action with the observation immediately before it.

### Append raw episodes to an existing batch

To collect 10 more successful episodes and append them to an existing batch, run:

```bash
python -m data_collector.collector --task single-pick-and-place \
  --episodes 10 --append-to data/single-pick-and-place/OLD_BATCH
```

Replace the path after `--append-to` with your batch folder. Existing batches directly under `data/` still work. The collector starts one past the highest recorded spawn seed, saves a separate new batch, and appends successful recordings to the original. It skips duplicates and keeps the original folder name.

### Export a batch to LeRobot

With [LeRobot installed](#3-set-up-so101-lerobot), you can export all successful episodes in an existing batch without collecting again. Choose a fresh output directory:

```bash
batch=data/single-pick-and-place/OLD_BATCH
.venv/so101-lerobot/bin/python lerobot_tools/convert_to_lerobot.py \
  --output "$batch/lerobot_combined" "$batch"/episodes/episode_*
```

## 3. Fine-tune a LeRobot policy

The project’s launcher runs [`lerobot.scripts.lerobot_train`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_train.py) from the installed LeRobot package, so training uses the same code as LeRobot’s own command-line tool. The launcher checks the dataset and passes the model, camera mappings, and output directory to LeRobot.

```bash
.venv/so101-lerobot/bin/python -m lerobot_tools.train \
  <dataset> --task <task-name> --model <owner/model> \
  --steps <steps> --batch-size <batch-size>
```

Run the command from the project root. Replace `<dataset>` with the batch folder or its `lerobot/` directory. Use the same registered task name you passed to the collector. If you omit `--task` or `--model`, the launcher defaults to `single-pick-and-place` and `lerobot/smolvla_base`, respectively.

To select a pretrained policy, copy its full `owner/model` ID from the [LeRobot model list](https://huggingface.co/lerobot/models). Check the model card for required dependencies and input features.

### Example with SmolVLA

This example fine-tunes SmolVLA on the 50-episode dataset from [Section 2](#2-collect-your-first-dataset). Install the SmolVLA extra as described in [Setup step 3](#3-set-up-so101-lerobot) and replace the example batch path with yours.

```bash
.venv/so101-lerobot/bin/python -m lerobot_tools.train \
  data/single-pick-and-place/20_12_2026_50ep \
  --task single-pick-and-place \
  --model lerobot/smolvla_base \
  --steps 20000 --batch-size 4
```

For this task, the launcher maps the `front` and `wrist` cameras to `camera1` and `camera2`. Training uses CUDA by default. LeRobot saves a checkpoint every 1,000 steps and at the end.

### Where training saves checkpoints

Each run gets its own directory directly under `outputs/train/`. The launcher prints the path when training starts.

```text
outputs/train/so101_<model>_<task>_<episode_count>ep/
```

| Part | How the launcher chooses it | Example |
|---|---|---|
| `model` | The part of the model ID after `/` | `smolvla_base` |
| `task` | The registered name selected with `--task` | `single-pick-and-place` |
| `episode_count` | `total_episodes` in the export’s `meta/info.json` | `50` |

The example above creates `outputs/train/so101_smolvla_base_single-pick-and-place_50ep/`. If that directory already exists, the launcher tries `_2`, then `_3`, and so on.

The count comes from the selected export. If you append 10 episodes to the original batch and train on the combined export, the run name ends in `_60ep`.

To choose your own path, add `--output-dir outputs/train/my-run`. Use a new directory outside the dataset export. Add `--dry-run` to check the dataset metadata and preview the training command, including the output path.

### Resume training from a checkpoint

If training stops early, resume from a checkpoint to keep the progress you saved. For example, if a 20,000-step run stops at step 12,400, you can pick up from the checkpoint at step 12,000.

Use the run directory printed by your launcher in the commands below. Point `--config_path` to the latest checkpoint’s `train_config.json`:

```bash
.venv/so101-lerobot/bin/python -m lerobot_tools.resume_smolvla \
  --config_path=outputs/train/so101_smolvla_base_single-pick-and-place_50ep/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
```

LeRobot restores the model, optimizer, and learning rate schedule. To extend the run, set `--steps` to the new total.

### Resume training with learning rate warmup

If you extend a completed run, the learning rate may already be low enough that each update changes the policy very little. Warmup lets you increase the size of those updates gradually so you can continue fine-tuning without a sudden jump in the learning rate.

The project’s `resume_cosine` scheduler raises the learning rate to its peak over 2,000 steps, then gradually lowers it along a cosine curve. This example starts at step 20,000 and ends at step 30,000:

```bash
.venv/so101-lerobot/bin/python -m lerobot_tools.resume_smolvla \
  --config_path=outputs/train/so101_smolvla_base_single-pick-and-place_50ep/checkpoints/020000/pretrained_model/train_config.json \
  --resume=true --steps=30000 \
  --scheduler.type=resume_cosine \
  --scheduler.resume_step=20000 \
  --scheduler.num_warmup_steps=2000 \
  --scheduler.num_decay_steps=30000
```

Set `--scheduler.resume_step` to the checkpoint step where the warmup begins. Set `--scheduler.num_decay_steps` to the step where the decay ends.

If training is interrupted again, point `--config_path` to the latest checkpoint and keep the original scheduler settings so the warmup stays anchored to step 20,000.

## 4. Evaluate your policy

Run these commands from the project root to evaluate a SmolVLA policy in Isaac Sim. Both commands accept a checkpoint directory or its `pretrained_model/` subdirectory. Use the same `--task` and `--task-description` you used during collection. Both commands default to `single-pick-and-place`.

The examples below use the latest checkpoint from the [SmolVLA training run in Section 3](#3-fine-tune-a-lerobot-policy) and the red cube scene from [Section 2](#2-collect-your-first-dataset).

### Run a single rollout

```bash
.venv/so101-lerobot/bin/python -m evaluation.rollout \
  <checkpoint> --task <task-name> \
  --task-description "<instruction>"
```

A rollout runs one episode using the saved task scene. To watch the policy try to pick up the red cube and place it in the tray, run the following command.

```bash
.venv/so101-lerobot/bin/python -m evaluation.rollout \
  outputs/train/so101_smolvla_base_single-pick-and-place_50ep/checkpoints/last/pretrained_model \
  --task-description "Pick up the red cube and place it in the tray."
```

### Run a benchmark

```bash
.venv/so101-lerobot/bin/python -m evaluation.benchmark \
  <checkpoint> [<additional-checkpoint> ...] \
  --task <task-name> --task-description "<instruction>" \
  --spawns-per-cell <count> --output-dir <new-directory>
```

The benchmark runs multiple rollouts across the spawn grid in the saved task scene. It reports overall and per-cell success rates in `summary.csv`. The default is two starting positions per valid cell.

This example tests the same checkpoint at 10 different cube starting positions per valid cell.

```bash
.venv/so101-lerobot/bin/python -m evaluation.benchmark \
  outputs/train/so101_smolvla_base_single-pick-and-place_50ep/checkpoints/last/pretrained_model \
  --task-description "Pick up the red cube and place it in the tray." \
  --spawns-per-cell 10 \
  --output-dir outputs/benchmark/so101
```

Choose a new output directory for each benchmark. To compare checkpoints, pass their paths together, separated by spaces. Each checkpoint gets the same starting positions, policy seed, step limit, and success criteria.

To preview a different grid, run `python scripts/scene.py view --task single-pick-and-place --grid ROWS COLUMNS` with your desired row and column counts. Replace `view` with `save` to save the grid in the task scene.

## Optional Hugging Face upload

To publish a formatted batch as a **new private dataset**, sign in with a write token and choose an unused repository name. Upload only the batch's `lerobot/` directory:

```bash
.venv/so101-lerobot/bin/hf auth login
.venv/so101-lerobot/bin/hf upload YOUR_USERNAME/so101-pick-place-batch \
    data/single-pick-and-place/20_12_2026_50ep/lerobot . --repo-type dataset --private
```

Appending to an existing LeRobot dataset requires merging the episode indices, files, and metadata. A direct folder upload to an existing dataset can overwrite files because each local export starts at episode index zero. The current [upload script](lerobot_tools/upload_dataset.py) targets the earlier dataset layout and has no batch-append command.

## Project structure

```text
so101-robot-learning/
├── core/
│   ├── config.py                   # Shared robot and workspace settings
│   ├── simulator.py                # Isaac Sim wrapper
│   ├── scene.py                    # Scene configuration and cube positions
│   ├── randomizer.py               # Cube placement and clearance checks
│   ├── episode.py                  # Home-before-spawn initialization
│   ├── motion.py                   # Shared homing and settling routines
│   └── recorder.py                 # Raw episode recording
├── data_collector/
│   ├── collector.py                # Collection CLI and batch loop
│   └── controller.py               # Scripted expert IK controller
├── scenes/
│   ├── template.json               # Reusable tabletop layout
│   └── single-pick-and-place.json  # Saved task scene
├── tasks/
│   ├── registry.py                 # Shared task selection
│   └── single_pick_and_place/      # Task settings and collector implementation
├── scripts/
│   ├── scene.py                    # Preview and save scene layouts and evaluation grids
│   └── append_episodes.py          # Append successful raw recordings to a batch
├── lerobot_tools/
│   ├── convert_to_lerobot.py       # Export a raw batch to LeRobot
│   ├── validate_lerobot.py         # Inspect the legacy local LeRobot dataset
│   ├── upload_dataset.py           # Upload a legacy dataset to the Hub
│   ├── train.py                    # Fine-tune a pretrained LeRobot policy
│   ├── train_smolvla.py            # Compatibility entry point
│   ├── resume_smolvla.py           # Resume training with a custom LR schedule
│   └── inference.py                # Load a checkpoint and generate actions
├── evaluation/
│   ├── rollout.py                  # Single-episode policy evaluation
│   └── benchmark.py                # Paired stratified checkpoint evaluation
├── spawn_sampling.txt              # Sampling distribution notes
├── so101-tabletop-isaac/           # Git submodule
├── environment.yml
├── requirements.txt
├── install.sh
├── .gitignore
├── .gitmodules
└── README.md
```

## Reference environment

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

## Simulation dependency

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

## Dependency management

- `environment.yml`: Python runtime and Conda configuration.
- `requirements.txt`: Direct Python dependencies and upstream requirements.
- `install.sh`: Automated installation procedure.
- `.gitmodules`: External source code dependencies.
- `.gitignore`: Excludes installed environments, caches, and generated files.

Installed dependencies and generated datasets are not stored in Git.

## Development roadmap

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
