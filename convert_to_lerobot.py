import json
import numpy as np

from pathlib import Path
from PIL import Image

from huggingface_hub import HfApi
from lerobot.datasets import LeRobotDataset


# Configuration
SOURCE = Path("data/episodes/episode_002")
OUTPUT = Path("data/lerobot_so101_v1")

FPS = 30
ROBOT_TYPE = "so_follower"
CAMERAS = ["front", "wrist"]

# Use your authenticated Hugging Face username
username = HfApi().whoami()["name"]
REPO_ID = f"{username}/so101-smolvla-pick-place"


def main():


    # Load recordings
    states = np.load(SOURCE / "states.npy")
    actions = np.load(SOURCE / "actions.npy")

    with open(SOURCE / "metadata.json") as f:
        metadata = json.load(f)

    task = metadata["task"]

    assert len(states) == len(actions) + 1
    assert states.shape[1] == 6
    assert actions.shape[1] == 6

    fps = int(metadata.get("fps", FPS))

    # Generic joint labels; replace with JOINT_NAMES from your
    # environment configuration when available.
    joint_names = [
        f"joint_{i}" for i in range(states.shape[1])
    ]

    # Define LeRobot features
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"axes": joint_names},
        },

        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"axes": joint_names},
        },
    }

    for camera in CAMERAS:

        first_image = np.asarray(
            Image.open(
                SOURCE / "images" / camera / "000000.png"
            ).convert("RGB")
        )

        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": first_image.shape,
            "names": ["height", "width", "channels"],
        }

    # Create dataset
    dataset = LeRobotDataset.resume(
    repo_id=REPO_ID,
    root=OUTPUT,
    image_writer_threads=4,
)

    print("Existing episodes:", dataset.num_episodes)
    print("Existing frames:", dataset.num_frames)

# Prevent accidentally duplicating an episode
    if dataset.num_episodes != 2:
        dataset.finalize()
        raise RuntimeError(
            f"Expected 2 existing episodes, "
            f"found {dataset.num_episodes}."
        )

    # Convert episode
    for i in range(len(actions)):

        frame = {
            "observation.state": states[i],
            "action": actions[i],
            "task": task,
        }

        for camera in CAMERAS:

            image_path = (
                SOURCE / "images" / camera / f"{i:06d}.png"
            )

            image = np.asarray(
                Image.open(image_path).convert("RGB"),
                dtype=np.uint8,
            )

            frame[f"observation.images.{camera}"] = image

        dataset.add_frame(frame)

        if i % 50 == 0:
            print(f"Converted frame {i}/{len(actions)}")

    # Save episode and finalize dataset
    dataset.save_episode()
    dataset.finalize()

    print("\nConversion complete!")
    print("Repository ID:", REPO_ID)
    print("Dataset location:", OUTPUT)
    print("Episodes:", 1)
    print("Frames:", len(actions))
    print("FPS:", fps)


if __name__ == "__main__":
    main()