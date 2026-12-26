"""SmolVLA dataset settings for single pick and place."""

DATASET_REPO_ID = "local/so101-pick-and-place"
CAMERA_MAP = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}
