"""Shared task selection for scene editing, collection and evaluation."""

import json
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path

from core.config import CUBE_NAMES
from core.scene import CubeScene, SceneTask


@dataclass(frozen=True)
class Task:
    name: str
    package: str

    @property
    def directory(self):
        return Path(__file__).resolve().parent / self.package

    @property
    def scene_path(self):
        return self.directory / "scene.json"

    def environment(self):
        data = json.loads((self.directory / "task_environment.json").read_text(encoding="utf-8"))
        self.validate(SceneTask.from_data(data, CUBE_NAMES))
        return data

    def validate(self, task):
        if task.type != self.name or len(task.objects) != 1:
            raise ValueError(f"{self.name} requires exactly one target cube.")

    def default_scene(self, fallback=None):
        return self.scene_path if self.scene_path.exists() else fallback

    def load_scene(self, path=None):
        if path is None:
            path = self.default_scene()
        if path is None:
            environment = self.environment()
            return CubeScene.from_data({"cubes": environment["objects"], "task": environment})
        scene = CubeScene.from_file(path)
        if scene.task is None:
            cubes = [CUBE_NAMES[index] for index in scene.active_indices]
            scene = replace(scene, task=SceneTask.from_data(self.environment(), cubes))
        self.validate(scene.task)
        return scene

    def implementation(self):
        return import_module(f"tasks.{self.package}.task")

    def scene_cli(self):
        return import_module(f"tasks.{self.package}.cli")


DEFAULT_TASK = "single-pick-and-place"
TASKS = {DEFAULT_TASK: Task(DEFAULT_TASK, "single_pick_and_place")}
