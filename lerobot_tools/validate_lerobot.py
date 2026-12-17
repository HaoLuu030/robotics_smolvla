from lerobot.datasets import LeRobotDataset

REPO_ID = "HaoLu030/so101-smolvla-pick-place"

dataset = LeRobotDataset(
    repo_id=REPO_ID,
    root="data/lerobot_so101_v1"
)

print("Episodes:", dataset.num_episodes)
print("Frames:", len(dataset))
print("Features:", list(dataset.features.keys()))

# Read one sample
sample = dataset[0]

print("\nSample keys:", sample.keys())

print("State shape:", sample["observation.state"].shape)
print("Action shape:", sample["action"].shape)

print(
    "Front camera shape:",
    sample["observation.images.front"].shape
)

print(
    "Wrist camera shape:",
    sample["observation.images.wrist"].shape
)
