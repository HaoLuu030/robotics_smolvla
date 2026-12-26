"""Shared task selection for scene editing, collection, training and evaluation."""

import json
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path

from core.config import CUBE_NAMES
from core.scene import DEFAULT_SCENE_PATH, CubeScene, SceneTask


@dataclass(frozen=True)
class Task:
    name: str
    package: str

    @property
    def directory(self):
        return Path(__file__).resolve().parent / self.package

    @property
    def scene_path(self):
        return DEFAULT_SCENE_PATH.parent / f"{self.name}.json"

    def environment(self):
        data = json.loads((self.directory / "task_environment.json").read_text(encoding="utf-8"))
        self.validate(SceneTask.from_data(data, CUBE_NAMES))
        return data

    def validate(self, task):
        if task.type != self.name or len(task.objects) != 1:
            raise ValueError(f"{self.name} requires exactly one target cube.")

    def resolve_scene(self, path=None):
        if path is not None:
            return path
        return self.scene_path if self.scene_path.exists() else DEFAULT_SCENE_PATH

    def load_scene(self, path=None):
        scene = CubeScene.from_file(self.resolve_scene(path))
        if scene.task is None:
            cubes = [CUBE_NAMES[index] for index in scene.active_indices]
            scene = replace(scene, task=SceneTask.from_data(self.environment(), cubes))
        self.validate(scene.task)
        return scene

    def implementation(self):
        return import_module(f"tasks.{self.package}.task")

    def scene_cli(self):
        return import_module(f"tasks.{self.package}.cli")

    def training(self):
        return import_module(f"tasks.{self.package}.training")


DEFAULT_TASK = "single-pick-and-place"
TASKS = {DEFAULT_TASK: Task(DEFAULT_TASK, "single_pick_and_place")}
