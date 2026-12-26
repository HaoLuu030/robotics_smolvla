import json
import time
import numpy as np

from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from PIL import Image

from core.storage import new_batch
from tasks.registry import DEFAULT_TASK


class EpisodeRecorder:

    def __init__(self, root_dir=None, fps=30, *, keep_failed=True, save_images=True):

        self.fps = float(fps)
        self.keep_failed = keep_failed
        self.save_images = save_images

        if self.fps <= 0:
            raise ValueError("FPS must be positive.")

        self.root_dir = new_batch(DEFAULT_TASK) / "episodes" if root_dir is None else Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.active = False

    def start_episode(
        self,
        initial_observation,
        initial_images,
        metadata
    ):

        if self.active:
            raise RuntimeError("Recording already active.")

        # Generate episode ID
        existing = []

        for path in self.root_dir.glob("episode_*"):
            try:
                existing.append(int(path.name.split("_")[1]))
            except ValueError:
                continue

        episode_id = max(existing, default=0) + 1
        self.episode_dir = Path(mkdtemp(prefix=".attempt-", dir=self.root_dir))

        # Create camera directories
        self.image_dirs = {}

        for camera in initial_images if self.save_images else ():

            image_dir = (
                self.episode_dir / "images" / camera
            )

            image_dir.mkdir(parents=True)

            self.image_dirs[camera] = image_dir

        # Initialize data buffers
        self.states = []
        self.actions = []

        self.observation_timestamps = []
        self.action_timestamps = []


        # Wall-clock measurements for diagnostics
        self.wall_clock_start = time.perf_counter()
        self.wall_clock_observation_timestamps = []

        self.done_flags = []

        self.step_index = 0

        self.metadata = {
            **metadata,
            "episode_id": episode_id,
            "status": "recording",
            "start_time": time.time(),
            "fps": self.fps,
            "control_period_s": 1.0 / self.fps,
            "timestamp_source": "simulation_step_index / fps"
        }

        self.active = True

        # Save initial observation (O0)
        self._save_observation(
            initial_observation,
            initial_images
        )

        self._save_metadata()

        print(f"[RECORDER] Episode {episode_id} started.")

    def _save_observation(self, observation, images):

        index = len(self.states)

        # Save robot state
        state = np.asarray(
            observation["agent_pos"],
            dtype=np.float32
        ).reshape(-1).copy()

        self.states.append(state)

        # Simulation-relative timestamp
        self.observation_timestamps.append(
            index / self.fps
        )

        # Actual wall-clock timestamp for diagnostics
        self.wall_clock_observation_timestamps.append(
            time.perf_counter() - self.wall_clock_start
        )       

        # Save camera images
        if not self.save_images:
            return
        if set(images) != set(self.image_dirs):
            raise ValueError("Camera set changed during recording.")

        for camera, image in images.items():

            image_path = (
                self.image_dirs[camera] / f"{index:06d}.png"
            )

            Image.fromarray(
                np.asarray(image, dtype=np.uint8)
            ).save(image_path, compress_level=1)

    def record_transition(
        self,
        action,
        next_observation,
        next_images,
        done=False
    ):

        if not self.active:
            raise RuntimeError("No active recording.")

        # Record action A(t)
        action = np.asarray(
            action,
            dtype=np.float32
        ).reshape(-1).copy()

        action_index = len(self.actions)

        self.actions.append(action)

        self.done_flags.append(bool(done))

        # Action starts at the current observation timestamp
        self.action_timestamps.append(
            self.observation_timestamps[-1]
        )

        # Record resulting observation O(t+1)
        self._save_observation(
            next_observation,
            next_images
        )

        self.step_index += 1

    def finish_episode(self, success, *, failure_reason=None):

        if not self.active:
            return

        if not success and not self.keep_failed:
            rmtree(self.episode_dir)
            self.active = False
            print(f"[RECORDER] Failed attempt discarded. Reason: {failure_reason or 'placement failed'}.")
            return

        # Verify temporal alignment
        assert len(self.states) == len(self.actions) + 1

        # Save numerical data
        np.save(
            self.episode_dir / "states.npy",
            np.stack(self.states)
        )

        np.save(
            self.episode_dir / "actions.npy",
            np.stack(self.actions) if self.actions else np.empty(
                (0, *self.states[0].shape), dtype=np.float32
            )
        )

        np.save(
            self.episode_dir / "observation_timestamps.npy",
            np.asarray(self.observation_timestamps)
        )

        np.save(
            self.episode_dir / "action_timestamps.npy",
            np.asarray(self.action_timestamps)
        )

        np.save(
            self.episode_dir / "done_flags.npy",
            np.asarray(self.done_flags, dtype=bool)
        )

        np.save(
            self.episode_dir / "wall_clock_observation_timestamps.npy",
            np.asarray(self.wall_clock_observation_timestamps)
        )       

        self.metadata.update({
            "status": "completed" if success else "failed",
            "success": bool(success),
            "num_observations": len(self.states),
            "num_actions": len(self.actions),
            "end_time": time.time()
        })
        if failure_reason is not None:
            self.metadata["failure_reason"] = failure_reason
        self._save_metadata()

        destination = self.root_dir / f"episode_{self.metadata['episode_id']:03d}"
        self.episode_dir.rename(destination)
        self.episode_dir = destination
        self.active = False

        print(
            f"[RECORDER] Episode finished. "
            f"Observations: {len(self.states)}, "
            f"Actions: {len(self.actions)}, "
            f"Success: {success}"
        )

    def _save_metadata(self):

        with open(
            self.episode_dir / "metadata.json",
            "w"
        ) as f:

            json.dump(
                self.metadata,
                f,
                indent=4
            )
