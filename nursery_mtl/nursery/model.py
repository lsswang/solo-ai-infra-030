"""共享读数主干 + 生长等级 / 叶色两个专用输出头。

参数分三组，各自拥有独立优化器与优化状态（动量等）：
* shared —— 共享主干，仅当本批至少一头存在有效标签时才参与更新；
* grade  —— 生长等级专用头，仅当本批生长标签有效数 > 0 时参与更新；
* color  —— 叶色专用头，仅当本批叶色标签有效数 > 0 时参与更新。
某头无有效标签的批次，该头参数与其优化器状态必须逐位保留。
"""
from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn

GROUP_SHARED = "shared"
GROUP_GRADE = "grade"
GROUP_COLOR = "color"
HEAD_GROUPS = (GROUP_GRADE, GROUP_COLOR)
ALL_GROUPS = (GROUP_SHARED, GROUP_GRADE, GROUP_COLOR)


class Backbone(nn.Module):
    def __init__(self, n_features: int, hidden: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(x))))


class Head(nn.Module):
    def __init__(self, hidden: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(h)


class NurseryModel(nn.Module):
    def __init__(self, n_features: int, n_grade: int, n_color: int,
                 hidden: int = 16) -> None:
        super().__init__()
        self.backbone = Backbone(n_features, hidden)
        self.grade_head = Head(hidden, n_grade)
        self.color_head = Head(hidden, n_color)
        self.double()  # 全程双精度，配合 1e-9 梯度数值限差

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.grade_head(h), self.color_head(h)

    def group_named_parameters(self) -> dict[str, list[tuple[str, nn.Parameter]]]:
        return {
            GROUP_SHARED: list(self.backbone.named_parameters()),
            GROUP_GRADE: list(self.grade_head.named_parameters()),
            GROUP_COLOR: list(self.color_head.named_parameters()),
        }

    def group_state(self) -> dict[str, OrderedDict[str, torch.Tensor]]:
        """逐参数组取可序列化状态（张量 clone，避免别名）。"""
        out: dict[str, OrderedDict[str, torch.Tensor]] = {}
        for group, named in self.group_named_parameters().items():
            out[group] = OrderedDict((n, p.detach().clone()) for n, p in named)
        return out

    def load_group_state(self,
                         states: dict[str, OrderedDict[str, torch.Tensor]]) -> None:
        own = dict(self.named_parameters())
        for group, named in self.group_named_parameters().items():
            for n, _ in named:
                own[f"{self._prefix(group)}{n}"].copy_(states[group][n])

    @staticmethod
    def _prefix(group: str) -> str:
        return {"shared": "backbone.", "grade": "grade_head.",
                "color": "color_head."}[group]


def build_optimizers(model: NurseryModel, lr: float = 0.05,
                     momentum: float = 0.9
                     ) -> dict[str, torch.optim.SGD]:
    """每个参数组一个独立 SGD，动量状态彼此隔离、按有效标签各自推进。"""
    groups = model.group_named_parameters()
    return {
        name: torch.optim.SGD([p for _, p in params], lr=lr, momentum=momentum)
        for name, params in groups.items()
    }


def masked_loss(logits: torch.Tensor, labels: torch.Tensor,
                no_label: int = -1) -> tuple[torch.Tensor, int]:
    """仅对有效标签求交叉熵；返回 (标量损失, 有效标签数)。"""
    valid = labels != no_label
    n = int(valid.sum())
    if n == 0:
        return logits.new_zeros(()), 0
    return nn.functional.cross_entropy(logits[valid], labels[valid]), n
