# SO101 End-to-End Robot Learning Pipeline

This pipeline lets you train and evaluate LeRobot policies for the SO101 robotic arm in NVIDIA Isaac Sim. You can choose a compatible pretrained policy and extend the pipeline by registering new tabletop tasks.

The walkthrough uses SmolVLA and a single pick-and-place task as examples. You'll set up a tabletop scene, collect expert demonstrations, export them as a LeRobot dataset, then fine-tune and evaluate the policy.

## Workflow

1. [Preview and save a scene](#1-preview-and-save-a-scene), including cube spawn bounds, tray position, and gripper TCP calibration.
2. [Collect expert demonstrations](#2-collect-your-first-dataset) and export successful episodes to LeRobot v3.0.
3. [Fine-tune a LeRobot policy](#3-fine-tune-a-lerobot-policy) or resume from a saved training checkpoint.
4. [Evaluate your policy](#4-evaluate-your-policy) with individual rollouts and paired grid benchmarks.

## Environment Setup

The project uses two Python environments. Set up `so101-isaac` first. If you only need simulation and data collection, you can stop after step 2.

| Environment | Use it for | How to run commands |
|---|---|---|
| `so101-isaac` | Scene setup, simulation, and data collection | Activate the Conda environment and run `python` |
| `so101-lerobot` | Dataset export, SmolVLA training, and evaluation | Run `.venv/so101-lerobot/bin/python` from the project root |

### 1. Install prerequisites and clone the repository

Start in a Bash terminal on an Ubuntu x86-64 workstation. The scene preview opens a desktop window. Check that your NVIDIA RTX GPU and driver support the pinned Isaac Sim 6.2 release and CUDA 13. [NVIDIA Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)

Run these checks before downloading the environments. `nvidia-smi` should list your GPU. On the reference checkout the two Python environments occupy about 26 GB together. Allow additional space for installation caches, recordings, pretrained weights, and checkpoints.

```bash
uname -m
nvidia-smi
df -h "$HOME" .
```

Install Miniconda if you do not have Conda yet. Follow the Linux x86-64 instructions, enable shell initialization when prompted, reopen Bash, and check that `conda --version` works. If `conda activate` asks you to initialize your shell, run `conda init bash` and reopen the terminal. The project installer creates its environment under `$HOME/miniconda3/envs`. [Miniconda installation guide](https://www.anaconda.com/docs/getting-started/miniconda/install)

Install Git, Git LFS, and the required system libraries, then clone the repository with its submodules.

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs ffmpeg libxt6 libopengl0 libglu1-mesa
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

Wait for `Installation completed successfully.` The installer downloads the robot assets, checks Python dependencies, and verifies that PyTorch can use the GPU. In a new terminal, return to the cloned directory and repeat the activation command before running project commands.

If a previous attempt left a partial environment, the installer stops to protect it. After fixing the original error, you can retry in a fresh prefix and activate that same path.

```bash
SO101_ISAAC_PREFIX="$HOME/miniconda3/envs/so101-isaac-retry" bash install.sh
conda activate "$HOME/miniconda3/envs/so101-isaac-retry"
```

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

Check that the converter can import its dependencies. If you installed SmolVLA, also run the second command to check the training entry point.

```bash
.venv/so101-lerobot/bin/python lerobot_tools/convert_to_lerobot.py --check
.venv/so101-lerobot/bin/python -m lerobot_tools.resume_smolvla --help
```

The two environments share packages. In the tested LeRobot overlay, `pip check` reports conflicts for `requests`, `click`, `idna`, and `filelock` with Isaac Sim’s pins. The base simulation environment passes its own `pip check`. Use the converter check above and a simulator preview to check your installation.

## 1. Preview and save a scene

Run these commands from the project root with `so101-isaac` active. On the first launch, shader compilation can continue for several minutes after the console says `app ready`. Wait for the scene to appear, then close Isaac Sim before starting the next preview. The preview and simulation startup code set NVIDIA’s license-acceptance flag. Review the terms before launching. [Isaac Sim license](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html)

### Preview a scene

**Generic scene**

Open the layout in `scenes/template.json`.

```bash
python scripts/scene.py view
```

**Task scene**

Preview single pick and place. The legend shows the task, target cube, spawn bounds, TCP offset, and tray center. The preview uses the saved task scene included in the repository. If that file is missing, it uses the template and task defaults.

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

For a quick setup check, you can first run the command below with `--episodes 1`. A successful run prints the raw batch path and, with `--convert`, the export path. Use the 50-episode command for the training example.

Collect 50 successful episodes using the settings in `scenes/single-pick-and-place.json`.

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

The collector uses the registered task name and a shared batch ID for raw recordings and the LeRobot export. For example, the first batch on 20 December 2026 with `--convert` creates these directories.

```text
data/
├── raw/single-pick-and-place/20_12_2026_01/episodes/
└── lerobot/single-pick-and-place/20_12_2026_01/
```

The batch ID uses `DD_MM_YYYY` followed by a daily sequence number for that task. Replace `20_12_2026_01` in the examples below with the ID printed by your collector. With `--convert`, the collector exports successful episodes. Otherwise, it writes only the raw recordings. The export's `meta/info.json` records the number of successful episodes in `total_episodes`.

### Find and inspect recordings

Raw recordings are numbered from `episode_001` inside `episodes/`. Open an episode’s `metadata.json` to check the outcome, failure reason, spawn positions, and frame rate. To play the front camera recording, substitute your batch, episode, and frame rate in the command below.

```bash
ffplay -framerate 30 -autoexit \
  'data/raw/single-pick-and-place/20_12_2026_01/episodes/episode_001/images/front/%06d.png'
```

For the wrist camera, replace `images/front` with `images/wrist`.

`states.npy` contains measured joint positions, and `actions.npy` contains the commanded joint targets. There’s one extra observation at the start of each episode. LeRobot pairs each action with the observation immediately before it.

### Export a batch to LeRobot

If you collected without `--convert`, [install LeRobot](#3-set-up-so101-lerobot) and pass the raw batch folder to the converter. It creates the matching export under `data/lerobot/`. If you already have an export, skip this step or add `--refresh` to rebuild it.

```bash
.venv/so101-lerobot/bin/python lerobot_tools/convert_to_lerobot.py \
  --batch data/raw/single-pick-and-place/20_12_2026_01
```

To inspect the export and read its first sample, pass either the raw batch folder or the LeRobot export.

```bash
.venv/so101-lerobot/bin/python lerobot_tools/validate_lerobot.py \
  data/raw/single-pick-and-place/20_12_2026_01
```

## 3. Fine-tune a LeRobot policy

The project’s launcher runs [`lerobot.scripts.lerobot_train`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_train.py) from the installed LeRobot package, so training uses the same code as LeRobot’s own command-line tool. The launcher checks the dataset and passes the model, camera mappings, and output directory to LeRobot.

```bash
.venv/so101-lerobot/bin/python -m lerobot_tools.train \
  <dataset> --task <task-name> --model <owner/model> \
  --steps <steps> --batch-size <batch-size>
```

Run the command from the project root. Replace `<dataset>` with the raw batch folder or its paired LeRobot export. Older batches with a nested `lerobot/` directory still work. Use the same registered task name you passed to the collector. If you omit `--task` or `--model`, the launcher defaults to `single-pick-and-place` and `lerobot/smolvla_base`, respectively.

To select a pretrained policy, copy its full `owner/model` ID from the [LeRobot model list](https://huggingface.co/lerobot/models). Check the model card for required dependencies and input features.

### Example with SmolVLA

The first training run needs internet access to download pretrained weights from Hugging Face. This example fine-tunes SmolVLA on the 50-episode dataset from [Section 2](#2-collect-your-first-dataset). Install the SmolVLA extra as described in [Setup step 3](#3-set-up-so101-lerobot) and replace the example batch path with yours.

```bash
.venv/so101-lerobot/bin/python -m lerobot_tools.train \
  data/lerobot/single-pick-and-place/20_12_2026_01 \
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

A rollout runs one episode headlessly using the saved task scene and prints the result. To save camera frames for playback, add `--record-dir outputs/rollouts/red-cube`. Use the playback command from Section 2 with the episode path printed in the result.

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

To publish a formatted batch as a **new private dataset**, sign in with a write token and choose an unused repository name. Pass the raw batch folder or the LeRobot export. The script uploads the paired export. Add `--dry-run` to check the local batch and destination without publishing.

```bash
.venv/so101-lerobot/bin/hf auth login
.venv/so101-lerobot/bin/python lerobot_tools/upload_dataset.py \
  data/lerobot/single-pick-and-place/20_12_2026_01 \
  --repo-id YOUR_USERNAME/so101-pick-place-batch
```

Appending to an existing LeRobot dataset requires merging the episode indices, files, and metadata. A direct folder upload to an existing dataset can overwrite files because each local export starts at episode index zero. The [upload script](lerobot_tools/upload_dataset.py) requires a new repository name.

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
│   ├── recorder.py                 # Raw episode recording
│   └── storage.py                  # Matching raw and LeRobot batch paths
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
│   └── scene.py                    # Preview and save scene layouts and evaluation grids
├── lerobot_tools/
│   ├── convert_to_lerobot.py       # Export a raw batch to LeRobot
│   ├── validate_lerobot.py         # Inspect a local LeRobot export
│   ├── upload_dataset.py           # Upload a batch to a new private Hub dataset
│   ├── train.py                    # Fine-tune a pretrained LeRobot policy
│   ├── train_smolvla.py            # Compatibility entry point
│   ├── resume_smolvla.py           # Resume training with a custom LR schedule
│   └── inference.py                # Load a checkpoint and generate actions
├── evaluation/
│   ├── rollout.py                  # Single-episode policy evaluation
│   └── benchmark.py                # Paired stratified checkpoint evaluation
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
- [x] Validate a fresh Conda environment and LeRobot virtual environment on Ubuntu 24.04 x86-64, including one GPU collection, dataset export, and SmolVLA training step.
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
