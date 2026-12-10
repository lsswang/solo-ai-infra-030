"""合成植株数据：256 株、8 个地块，标签缺项按地块与批次精确布置。

标签缺项布置（用于复现缺陷场景）：
* plot 3 / plot 4：叶色标签整地块缺项 -> 按地块整组领取时出现连续两轮空叶色标签；
* plot 4：生长标签整地块缺项 -> 仅有一边（叶色）无标签的对齐样例；
* plot 7 最后一批：两头标签同时缺项 -> 任何头都不得更新；
* plot 1 前 4 株：生长标签零散缺项 -> 掩码覆盖样例。
所有张量一律 float64 / int64，保证后续梯度数值检验在双精度下进行。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

N_PLANTS = 256
N_FEATURES = 6
N_GRADE = 3   # 生长等级类数
N_COLOR = 4   # 叶色类数
N_PLOTS = 8
PLOT_SIZE = N_PLANTS // N_PLOTS
N_BATCHES = 30
SEED = 20261210

# 缺项标签统一用 -1 表示
NO_LABEL = -1

# 整块叶色无标签（相邻地块），其中 plot4 同时生长无标签，构成仅本地一边缺项
LEAF_EMPTY_PLOTS = (3, 4)
GRADE_EMPTY_PLOTS = (4,)
# 两头同时无标签的批次（plot7 最后一批，在分批函数里按 batch 标记）
BOTH_EMPTY_BATCHES = (29,)
# plot1 前 4 株生长标签零散缺项
SCATTER_GRADE_MISSING = (0, 1, 2, 3)
# 两种领取方式共享的“恢复锚点批”：空标签轮之后第一条带叶色有效标签的批次，
# 两种策略该批 (生长有效数, 叶色有效数) 完全对齐。
RECOVERY_ANCHOR_IDS = tuple(range(5 * PLOT_SIZE, 5 * PLOT_SIZE + PLOT_SIZE))


@dataclass(frozen=True)
class Batch:
    index: int
    ids: torch.Tensor            # 植株全局编号，int64
    plot: int                    # 本批所属地块；交错批为 -1
    n_grade: int                 # 生长等级有效标签数
    n_color: int                 # 叶色有效标签数
    is_recovery_anchor: bool    # 是否为空标签后的首条叶色恢复批

    def valid_tuple(self) -> tuple[int, int]:
        return (self.n_grade, self.n_color)


def _teacher_labels(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """固定教师网络由读数生成标签，保证数据可复现、两个进程完全同一份。"""
    g = torch.Generator(device="cpu").manual_seed(SEED + 17)
    w1 = torch.randn(N_FEATURES, 12, generator=g, dtype=torch.float64) * 0.6
    b1 = torch.randn(12, generator=g, dtype=torch.float64) * 0.1
    wg = torch.randn(12, N_GRADE, generator=g, dtype=torch.float64) * 0.5
    wc = torch.randn(12, N_COLOR, generator=g, dtype=torch.float64) * 0.5
    h = torch.tanh(x @ w1 + b1)
    grade = torch.argmax(h @ wg, dim=1).to(torch.int64)
    color = torch.argmax(h @ wc, dim=1).to(torch.int64)
    return grade, color


def make_dataset() -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(SEED)
    x = torch.randn(N_PLANTS, N_FEATURES, generator=g, dtype=torch.float64)
    grade, color = _teacher_labels(x)

    plot_of = torch.arange(N_PLANTS) // PLOT_SIZE
    for p in LEAF_EMPTY_PLOTS:
        color[plot_of == p] = NO_LABEL
    for p in GRADE_EMPTY_PLOTS:
        grade[plot_of == p] = NO_LABEL
    for i in SCATTER_GRADE_MISSING:
        grade[i] = NO_LABEL

    return {"x": x, "grade": grade, "color": color, "plot_of": plot_of}


def _make_batch(index: int, ids: list[int], plot: int,
                data: dict[str, torch.Tensor]) -> Batch:
    ids_t = torch.tensor(ids, dtype=torch.int64)
    n_grade = int((data["grade"][ids_t] != NO_LABEL).sum())
    n_color = int((data["color"][ids_t] != NO_LABEL).sum())
    return Batch(index, ids_t, plot, n_grade, n_color,
                 tuple(ids) == RECOVERY_ANCHOR_IDS)


def grouped_batches(data: dict[str, torch.Tensor]) -> list[Batch]:
    """按地块整组领取：每批只含同一地块，共 30 批，不跨地块。

    地块切批数 4/4/4/4/4/1/4/5 = 30；plot5 整地块单独成 1 批，
    正好是连续叶色空标签（plot3/4）之后的首条恢复锚点。
    plot3/4 叶色整地块缺项 -> 连续多个确认轮叶色有效数为 0；
    plot4 同时生长缺项 -> 仅本地一边无标签的对齐样例。
    """
    batches: list[Batch] = []
    cuts = [
        [8, 8, 8, 8],          # plot0：4 批
        [8, 8, 8, 8],          # plot1：4 批
        [8, 8, 8, 8],          # plot2：4 批
        [8, 8, 8, 8],          # plot3：4 批（叶色全缺）
        [8, 8, 8, 8],          # plot4：4 批（叶色+生长全缺）
        [PLOT_SIZE],           # plot5：1 批 32 株，恢复锚点
        [8, 8, 8, 8],          # plot6：4 批
        [7, 7, 6, 6, 6],       # plot7：5 批，末批两头标签同时置缺
    ]
    assert sum(len(c) for c in cuts) == N_BATCHES
    idx = 0
    for p in range(N_PLOTS):
        start = p * PLOT_SIZE
        for size in cuts[p]:
            ids = list(range(start, start + size))
            b = _make_batch(idx, ids, p, data)
            if idx in BOTH_EMPTY_BATCHES:
                # plot7 最后一批两头标签同时置缺
                data["grade"][b.ids] = NO_LABEL
                data["color"][b.ids] = NO_LABEL
                b = _make_batch(idx, ids, p, data)
            batches.append(b)
            idx += 1
            start += size
    assert idx == N_BATCHES
    return batches


def interleaved_batches(data: dict[str, torch.Tensor]) -> list[Batch]:
    """交错领取：把 256 株打散成 30 批，各 CPU 进程交错取批。

    第 16-19 批完全由 plot3/4 植株组成（连续四轮叶色空标签），
    第 20 批与按地块策略的恢复锚点使用同一组 32 株植株，
    使两种策略首条叶色恢复更新的有效数对齐、可逐策略复测。
    """
    anchor = list(RECOVERY_ANCHOR_IDS)
    empty_pool = [i for i in range(3 * PLOT_SIZE, 5 * PLOT_SIZE)]  # plot3/4
    rest = [i for i in range(N_PLANTS)
            if i not in set(anchor) and i not in set(empty_pool)]
    rng = torch.Generator(device="cpu").manual_seed(SEED + 5)
    perm = torch.randperm(len(rest), generator=rng).tolist()
    rest = [rest[i] for i in perm]

    # 30 批、256 株：第 20 号锚点 32 株；第 16-19 号各 16 株叶色空批；
    # 其余 25 批平分 160 株。
    n_other = 25
    n_eight = (len(rest) - 6 * n_other) // (8 - 6)
    n_six = n_other - n_eight
    other_sizes = [8] * n_eight + [6] * n_six
    assert len(other_sizes) == n_other and sum(other_sizes) == len(rest)
    before = other_sizes[:16]                 # 第 0-15 批
    empty_sizes = [16, 16, 16, 16]            # 第 16-19 批，64 株 plot3/4
    after = other_sizes[16:]                  # 第 21-29 批
    sizes = before + empty_sizes + [32] + after
    assert len(sizes) == N_BATCHES and sum(sizes) == N_PLANTS

    rng2 = torch.Generator(device="cpu").manual_seed(SEED + 9)
    empty_perm = torch.randperm(len(empty_pool), generator=rng2).tolist()
    empty_shuffled = [empty_pool[i] for i in empty_perm]

    batches: list[Batch] = []
    cursor = empty_cursor = 0
    for k, size in enumerate(sizes):
        if k == 20:
            ids = anchor
        elif 16 <= k <= 19:
            ids = empty_shuffled[empty_cursor:empty_cursor + size]
            empty_cursor += size
        else:
            ids = rest[cursor:cursor + size]
            cursor += size
        assert len(ids) == size
        batches.append(_make_batch(k, ids, -1, data))
    assert cursor == len(rest) and empty_cursor == len(empty_pool)
    return batches
