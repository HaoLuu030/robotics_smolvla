from lerobot.datasets import LeRobotDataset

REPO_ID = "HaoLu030/so101-smolvla-pick-place"

dataset = LeRobotDataset(
    repo_id=REPO_ID,
    root="data/lerobot_so101_v1"
)

dataset.push_to_hub(
    private=True,
    license=None,
    tags=["so101", "isaac-sim", "lerobot", "smolvla"]
)

print("Dataset uploaded successfully!")
