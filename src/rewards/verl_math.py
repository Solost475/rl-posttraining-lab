"""仅由 E8 的独立 verl 环境导入。"""

import json
import os
from fractions import Fraction
from pathlib import Path
from typing import Any

from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

from rewards.verifier import VerifierConfig, verify_response


class MathRewardManager(RewardManagerBase):
    def __init__(self, config: Any, tokenizer: Any, compute_score: Any, **kwargs: Any):
        super().__init__(config, tokenizer, compute_score)
        self.limit = config.data.max_response_length
        self.logfile = Path(os.environ["E8_SAMPLE_LOG"])

    async def run_single(self, data: Any) -> dict:
        row = data[0]
        meta = row.non_tensor_batch["extra_info"]
        tokens = row.batch["responses"]
        # 保留真 EOS，截断必须用真实 token 长度判断，不能由解码后的字符串估算。
        length = int(row.batch["attention_mask"][-len(tokens) :].sum())
        ids = tokens[:length].tolist()
        truncated = length >= self.limit and ids[-1] not in meta["eos_ids"]
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        verification = verify_response(
            text,
            row.non_tensor_batch["reward_model"]["ground_truth"],
            config=VerifierConfig(absolute_tolerance=Fraction(meta["tolerance"])),
            truncated=truncated,
        )
        # 单个 reward worker 同步追加，失败时也保留已评分的生成成本。
        with self.logfile.open("a", encoding="utf-8") as stream:
            print(
                json.dumps(
                    {
                        "id": meta["qid"],
                        "split": meta["split"],
                        "tokens": length,
                        "outcome": verification.outcome,
                        "reward": verification.reward,
                        "text": text,
                        "truncated": truncated,
                    },
                    ensure_ascii=False,
                ),
                file=stream,
            )
        return {
            "reward_score": float(verification.reward),
            "reward_extra_info": {
                "acc": float(verification.reward),
                "generated_tokens": length,
                "truncated": int(truncated),
            },
        }
