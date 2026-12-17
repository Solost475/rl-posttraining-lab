"""单卡 E8 的 AdamW 记录器。verl 的 global_step 计的是采样轮。"""

import json
import os
from time import monotonic
from typing import Any

from torch.optim import AdamW


class LoggedAdamW(AdamW):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.updates = 0
        self.started = monotonic()
        self.register_step_post_hook(self._record)

    def _record(self, optimizer: AdamW, args: tuple, kwargs: dict) -> None:
        # 仅在优化器真实执行后落盘，跳过非有限梯度时不会虚增步数。
        self.updates += 1
        row = {
            "optimizer_step": self.updates,
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": monotonic() - self.started,
        }
        with open(os.environ["E8_OPTIMIZER_LOG"], "a", encoding="utf-8") as stream:
            print(json.dumps(row), file=stream)
