"""端到端验收测试：把需求条款逐条落成可独立运行的断言。

运行：python3 -m nursery.acceptance
全部通过后打印 ACCEPTANCE PASS。
"""
from __future__ import annotations

import copy

import torch

from .data import (N_BATCHES, N_COLOR, N_GRADE, NO_LABEL, PLOT_SIZE,
                   make_dataset, grouped_batches, interleaved_batches)
from .model import GROUP_COLOR, GROUP_GRADE
from .spotcheck import FrozenProbe
from .train import Trainer, optimizer_fingerprint

REGION = torch.arange(32, dtype=torch.int64)


def test_dataset_shape_and_label_gaps() -> None:
    data = make_dataset()
    gb, ib = grouped_batches(make_dataset()), interleaved_batches(make_dataset())
    assert len(gb) == len(ib) == N_BATCHES == 30
    assert sum(b.ids.numel() for b in gb) == 256
    assert torch.equal(torch.cat([b.ids for b in gb]).sort().values,
                       torch.arange(256))
    # plot3/4 叶色整地块缺项；plot4 生长也缺项
    assert (data["color"][3 * PLOT_SIZE:5 * PLOT_SIZE] == NO_LABEL).all()
    assert (data["grade"][4 * PLOT_SIZE:5 * PLOT_SIZE] == NO_LABEL).all()
    # 两策略恢复锚点同组植株、有效数对齐
    ag = next(b for b in gb if b.is_recovery_anchor)
    ai = next(b for b in ib if b.is_recovery_anchor)
    assert ag.valid_tuple() == ai.valid_tuple() == (32, 32)
    assert set(ag.ids.tolist()) == set(ai.ids.tolist())


def test_head_and_optimizer_state_bitwise_preserved() -> None:
    data = make_dataset()
    gb = grouped_batches(data)
    trainer = Trainer(data, REGION, N_GRADE, N_COLOR)
    # 取一个两头皆空批（grouped plot4 的批，batch_index=16..19）
    empty_batch = next(b for b in gb if b.n_grade == 0 and b.n_color == 0)
    model, opts = trainer.model, trainer.optimizers
    params_before = copy.deepcopy(model.state_dict())
    opt_before = {k: copy.deepcopy(o.state_dict()) for k, o in opts.items()}
    trainer._step(empty_batch)
    for k, p in model.state_dict().items():
        assert torch.equal(params_before[k], p), f"两头皆空批改动了 {k}"
    for k in opts:
        assert opts[k].state_dict() == opt_before[k], \
            f"两头皆空批改动了 {k} 优化器状态"

    # 仅叶色缺项批（plot3）：叶色头参数与动量逐位不动，生长头与共享主干更新
    color_empty = next(b for b in gb if b.n_grade > 0 and b.n_color == 0)
    color_params_before = {n: p.detach().clone()
                           for n, p in model.color_head.named_parameters()}
    color_opt_before = optimizer_fingerprint(opts[GROUP_COLOR])
    grade_params_before = {n: p.detach().clone()
                           for n, p in model.grade_head.named_parameters()}
    trainer._step(color_empty)
    for n, p in model.color_head.named_parameters():
        assert torch.equal(color_params_before[n], p)
    assert optimizer_fingerprint(opts[GROUP_COLOR]) == color_opt_before
    assert any(not torch.equal(grade_params_before[n], p)
               for n, p in model.grade_head.named_parameters()), \
        "生长头在有标签批应当推进"


def test_version_advance_only_on_valid_labels() -> None:
    data = make_dataset()
    trainer = Trainer(data, REGION, N_GRADE, N_COLOR)
    trainer.train_batches(grouped_batches(data))
    confs = trainer.ledger.confirmations
    for a, b in zip(confs, confs[1:]):
        assert b.grade_version - a.grade_version == (1 if b.n_grade > 0 else 0)
        assert b.color_version - a.color_version == (1 if b.n_color > 0 else 0)
        # 空标签确认抽检指纹沿用上一版
        if b.n_color == 0:
            assert b.color_spot_hash == a.color_spot_hash
            assert b.color_version == a.color_version


def test_frozen_spot_check_uses_confirmed_weights_only() -> None:
    data = make_dataset()
    trainer = Trainer(data, REGION, N_GRADE, N_COLOR)
    trainer.train_batches(grouped_batches(data))
    probe = FrozenProbe()
    # 训练态叶色头在空轮后与最新冻结版不同也无妨——报告只允许引用冻结版
    for head in (GROUP_GRADE, GROUP_COLOR):
        for version in sorted(trainer.ledger.frozen[head]):
            ev1 = probe.check(data["x"][REGION], trainer.ledger, head, version)
            ev2 = probe.check(data["x"][REGION], trainer.ledger, head, version)
            assert ev1["output_hash"] == ev2["output_hash"], "抽检不可复现"
            assert ev1["identity"] == f"{head}@v{version}"
    # 无更新头仍可核上一确认版（v0 初始冻结始终存在）
    assert 0 in trainer.ledger.frozen[GROUP_COLOR]


def test_recovery_replay_bitwise_and_resume() -> None:
    data = make_dataset()
    trainer = Trainer(data, REGION, N_GRADE, N_COLOR)
    trainer.train_batches(grouped_batches(data))
    rec = trainer.recovery
    assert rec is not None and rec.empty_streak_before >= 2
    assert rec.replay_matches
    assert rec.head_delta_hash == rec.replay_delta_hash


def test_gradient_tolerance() -> None:
    from .gradcheck import TOL, check_gradients
    for r in check_gradients().values():
        assert r["max_abs_deviation"] <= TOL == 1e-9


def main() -> None:
    tests = [
        test_dataset_shape_and_label_gaps,
        test_head_and_optimizer_state_bitwise_preserved,
        test_version_advance_only_on_valid_labels,
        test_frozen_spot_check_uses_confirmed_weights_only,
        test_recovery_replay_bitwise_and_resume,
        test_gradient_tolerance,
    ]
    for t in tests:
        t()
        print(f"[ok] {t.__name__}")
    print("ACCEPTANCE PASS")


if __name__ == "__main__":
    main()
