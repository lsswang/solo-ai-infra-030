"""地区抽检：冻结版权重复算，报告只引用确认证据。

抽检身份 = (头名, 冻结版次)；输出指纹由双精度 logits 原始字节产生。
某头在该地区没有有效更新时，继续可核上一个确认版——
冻结表里天然保留旧版权重，且这一头的状态不会妨碍另一头推进。

FrozenProbe 只构造一次模型，后续每次抽检原地换冻结权重，
避免在大量确认版次上重复构造网络、压低 CPU 与耗时。
"""
from __future__ import annotations

import torch

from .data import N_COLOR, N_GRADE, N_FEATURES
from .ledger import Ledger, tensor_fingerprint
from .model import GROUP_GRADE, GROUP_COLOR, NurseryModel


class FrozenProbe:
    """只读冻结证据的抽检器：一个常驻模型，按 (head, version) 换装。"""

    def __init__(self) -> None:
        self.model = NurseryModel(N_FEATURES, N_GRADE, N_COLOR)
        self.model.eval()
        self._params = dict(self.model.named_parameters())

    def check(self, x_region: torch.Tensor, ledger: Ledger,
              head: str, version: int) -> dict:
        head_prefix = "grade_head." if head == GROUP_GRADE else "color_head."
        head_state = ledger.frozen_state(head, version)
        backbone_state = ledger.backbone_for_version(head, version)
        with torch.no_grad():
            for name, t in head_state.items():
                self._params[head_prefix + name].copy_(t)
            for name, t in backbone_state.items():
                self._params["backbone." + name].copy_(t)
            grade_logits, color_logits = self.model(x_region)
        logits = grade_logits if head == GROUP_GRADE else color_logits
        return {
            "head": head,
            "version": version,
            "identity": f"{head}@v{version}",
            "output_hash": tensor_fingerprint(logits),
            "argmax": logits.argmax(dim=1).tolist(),
        }


def region_spot_check(x_region: torch.Tensor, ledger: Ledger,
                      head: str, version: int) -> dict:
    """一次性抽检（内部自建探针）；批量复算请直接复用 FrozenProbe。"""
    return FrozenProbe().check(x_region, ledger, head, version)


def confirm_spot_outputs(x_region: torch.Tensor, model: NurseryModel
                         ) -> dict[str, torch.Tensor]:
    """确认时刻：在 eval 模式下对地区读数产生两头 logits 证据。"""
    model.eval()
    with torch.no_grad():
        g, c = model(x_region)
    model.train()
    return {GROUP_GRADE: g.clone(), GROUP_COLOR: c.clone()}
