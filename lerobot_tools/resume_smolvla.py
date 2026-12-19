"""Resume LeRobot with a warmup measured from the original resume step."""

import math
from dataclasses import dataclass

from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig, LRSchedulerConfig
from torch.optim.lr_scheduler import LambdaLR


@LRSchedulerConfig.register_subclass("resume_cosine")
@dataclass
class ResumeCosineSchedulerConfig(CosineDecayWithWarmupSchedulerConfig):
    resume_step: int = 20_000
    start_lr: float = 2.5e-6

    def build(self, optimizer, num_training_steps):
        warmup_end = self.resume_step + self.num_warmup_steps
        if not 0 <= self.resume_step < warmup_end < self.num_decay_steps <= num_training_steps:
            raise ValueError("Expected resume step < warmup end < decay end <= training steps.")
        if not 0 < self.start_lr <= self.peak_lr or not 0 < self.decay_lr <= self.peak_lr:
            raise ValueError("Start and decay learning rates must be positive and at most peak_lr.")

        def learning_rate(step):
            if step <= warmup_end:
                progress = max(0, step - self.resume_step) / self.num_warmup_steps
                return self.start_lr + progress * (self.peak_lr - self.start_lr)
            progress = min(1, (step - warmup_end) / (self.num_decay_steps - warmup_end))
            return self.decay_lr + (self.peak_lr - self.decay_lr) * (1 + math.cos(math.pi * progress)) / 2

        # LambdaLR restores the original base_lrs from the checkpoint. The
        # optimizer configuration must retain those same initial learning rates.
        return LambdaLR(optimizer, [
            lambda step, base_lr=group["lr"]: learning_rate(step) / base_lr
            for group in optimizer.param_groups
        ])


if __name__ == "__main__":
    from lerobot.scripts.lerobot_train import main

    main()
