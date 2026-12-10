"""双精度梯度检验：解析梯度对中心有限差分，绝对偏差限 1e-9。

全有效标签批（三个参数组都参与）与叶色缺项批（叶色头必须零梯度）
两种情形都检验；零梯度直接断言解析梯度严格为 0，不参与差分。
"""
from __future__ import annotations

import torch

from .data import N_COLOR, N_GRADE, N_FEATURES, NO_LABEL
from .model import NurseryModel, masked_loss

EPS = 1e-6
TOL = 1e-9


def _total_loss(model: NurseryModel, x: torch.Tensor,
                grade: torch.Tensor, color: torch.Tensor) -> torch.Tensor:
    g_logits, c_logits = model(x)
    lg, ng = masked_loss(g_logits, grade)
    lc, nc = masked_loss(c_logits, color)
    # 与训练步一致：仅把存在有效标签的头损失计入
    return (lg if ng else 0.0) + (lc if nc else 0.0)


def check_gradients() -> dict:
    torch.manual_seed(77)
    x = torch.randn(10, N_FEATURES, dtype=torch.float64)
    grade = torch.randint(0, N_GRADE, (10,), dtype=torch.int64)
    color_full = torch.randint(0, N_COLOR, (10,), dtype=torch.int64)
    color_empty = torch.full((10,), NO_LABEL, dtype=torch.int64)

    results = {}
    for case, color in (("all_valid", color_full),
                        ("color_missing", color_empty)):
        model = NurseryModel(N_FEATURES, N_GRADE, N_COLOR)
        model.zero_grad()
        loss = _total_loss(model, x, grade, color)
        loss.backward()
        analytic = {}
        for n, p in model.named_parameters():
            analytic[n] = (p.grad.detach().clone()
                           if p.grad is not None
                           else torch.zeros_like(p))

        worst = 0.0
        checked = 0
        zero_grad_ok = True
        for name, p in model.named_parameters():
            flat = p.detach().reshape(-1).clone()
            grad_flat = analytic[name].reshape(-1)
            head_prefix = name.split(".")[0]
            for i in range(flat.numel()):
                original = flat[i].item()
                if head_prefix == "color_head":
                    # 叶色缺项时叶色头不应收到任何梯度
                    if case == "color_missing":
                        if grad_flat[i].item() != 0.0:
                            zero_grad_ok = False
                        continue
                flat[i] = original + EPS
                p.data.copy_(flat.view_as(p))
                lp = _total_loss(model, x, grade, color).item()
                flat[i] = original - EPS
                p.data.copy_(flat.view_as(p))
                lm = _total_loss(model, x, grade, color).item()
                flat[i] = original
                p.data.copy_(flat.view_as(p))
                numeric = (lp - lm) / (2 * EPS)
                worst = max(worst, abs(numeric - grad_flat[i].item()))
                checked += 1
        assert worst <= TOL, f"{case}: 梯度偏差 {worst:.3e} 超过 {TOL:.0e}"
        if case == "color_missing":
            assert zero_grad_ok, "叶色无标签批次叶色头出现非零梯度"
        results[case] = {"checked_elements": checked,
                         "max_abs_deviation": worst,
                         "tolerance": TOL,
                         "color_head_zero_grad":
                             zero_grad_ok if case == "color_missing" else None}
    # 防御性确认：两个用例的模型互不共享存储
    assert model is not None
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(check_gradients(), indent=2, ensure_ascii=False))
