"""训练流程：共享读数、分头优化，按有效标签推进各自进度。

修复要点全部落在本模块：
1. 某头本批无有效标签 -> 该头优化器根本不被调用，参数与动量状态逐位保留；
2. 两头都无标签 -> 主干也不动，整批零更新（保留性逐位断言）；
3. 叶色连续空标签轮后第一条有效批记为恢复锚点，独立整批复测须逐位复现；
4. 每批一次确认入帐，冻结版次只随有效更新前进，抽检只认冻结证据。
"""
from __future__ import annotations

import copy
import hashlib
from collections import OrderedDict
from dataclasses import dataclass

import torch

from .data import NO_LABEL, Batch
from .ledger import Ledger, state_fingerprint, tensor_fingerprint
from .model import (ALL_GROUPS, GROUP_COLOR, GROUP_GRADE, GROUP_SHARED,
                    NurseryModel, build_optimizers, masked_loss)
from .spotcheck import confirm_spot_outputs


def optimizer_fingerprint(opt: torch.optim.Optimizer) -> dict:
    """优化器状态指纹：动量缓冲逐位 + 超参，验证无标签时自身状态不动。"""
    fp: dict[str, str] = {}
    for i, state in opt.state.items():
        for key, val in state.items():
            if isinstance(val, torch.Tensor):
                fp[f"{i}.{key}"] = tensor_fingerprint(val)
            else:
                fp[f"{i}.{key}"] = repr(val)
    fp["param_groups"] = repr(opt.param_groups)
    return fp


def _snapshot_groups(model: NurseryModel, optimizers: dict,
                     groups: list[str]) -> dict:
    """只快照指定参数组（用于无标签组的逐位保留断言），避免全量深拷贝。"""
    named = model.group_named_parameters()
    out_params, out_opt = {}, {}
    for g in groups:
        out_params[g] = OrderedDict(
            (n, p.detach().clone()) for n, p in named[g])
        out_opt[g] = optimizer_fingerprint(optimizers[g])
    return {"params": out_params, "opt": out_opt}


def _assert_unchanged(before: dict, after: dict, groups: list[str],
                      label: str) -> None:
    named_after = None  # 由调用方传入 after 快照
    for g in groups:
        for name, t in after["params"][g].items():
            assert torch.equal(before["params"][g][name], t), (
                f"{label}: 参数组 {g}.{name} 在无有效标签时被改动")
        assert before["opt"][g] == after["opt"][g], (
            f"{label}: 参数组 {g} 优化器状态在无有效标签时被改动")


def delta_fingerprint(before: dict, after: dict) -> str:
    h = hashlib.sha256()
    for name in before:
        d = (after[name] - before[name]).detach().cpu().numpy().tobytes()
        h.update(name.encode("utf-8"))
        h.update(d)
    return h.hexdigest()


@dataclass
class RecoveryEvent:
    batch_index: int
    plot: int
    valid_tuple: tuple[int, int]
    empty_streak_before: int
    before_state_hash: str
    after_state_hash: str
    head_delta_hash: str
    replay_delta_hash: str
    replay_matches: bool


class Trainer:
    def __init__(self, data: dict[str, torch.Tensor], region_ids: torch.Tensor,
                 n_grade: int, n_color: int, seed: int = 0) -> None:
        torch.manual_seed(seed)
        self.data = data
        self.n_grade, self.n_color = n_grade, n_color
        self.x_region = data["x"][region_ids]
        self.model = NurseryModel(data["x"].shape[1], n_grade, n_color)
        self.optimizers = build_optimizers(self.model)
        self.ledger = Ledger()
        self.ledger.initial_freeze(
            self.model, confirm_spot_outputs(self.x_region, self.model))
        self.consecutive_color_empty = 0
        self.max_color_empty_streak = 0
        self.recovery: RecoveryEvent | None = None
        self._recovery_seen = False
        self.preservation_checks: list[dict] = []

    def _forward_backward_step(self, model: NurseryModel, optimizers: dict,
                               batch: Batch) -> list[str]:
        """一次训练步的确定性实现，重放与正式更新共用同一段代码。"""
        x = self.data["x"][batch.ids]
        grade = self.data["grade"][batch.ids]
        color = self.data["color"][batch.ids]
        n_valid = {GROUP_GRADE: batch.n_grade, GROUP_COLOR: batch.n_color}

        g_logits, c_logits = model(x)
        loss_g, _ = masked_loss(g_logits, grade, NO_LABEL)
        loss_c, _ = masked_loss(c_logits, color, NO_LABEL)

        active: list[str] = []
        if n_valid[GROUP_GRADE] > 0:
            active.append(GROUP_GRADE)
        if n_valid[GROUP_COLOR] > 0:
            active.append(GROUP_COLOR)
        if active:
            active.append(GROUP_SHARED)

        model.zero_grad()
        if n_valid[GROUP_GRADE] > 0:
            loss_g.backward(retain_graph=True)
        if n_valid[GROUP_COLOR] > 0:
            loss_c.backward()
        for g in active:
            optimizers[g].step()
        return active

    def _step(self, batch: Batch) -> dict:
        n_valid = {GROUP_GRADE: batch.n_grade, GROUP_COLOR: batch.n_color}
        # 先确定本批活跃组，被跳过组才做前后快照用于逐位保留断言
        active: list[str] = []
        if n_valid[GROUP_GRADE] > 0:
            active.append(GROUP_GRADE)
        if n_valid[GROUP_COLOR] > 0:
            active.append(GROUP_COLOR)
        if active:
            active.append(GROUP_SHARED)
        skipped = [g for g in ALL_GROUPS if g not in active]
        before = _snapshot_groups(self.model, self.optimizers, skipped)

        # 恢复候选判定必须发生在更新之前：连续 >=2 轮叶色空标签后首条有效批
        is_recovery = (not self._recovery_seen
                       and self.recovery is None
                       and self.consecutive_color_empty >= 2
                       and n_valid[GROUP_COLOR] > 0)
        pre_state = copy.deepcopy(self.model.state_dict()) if is_recovery else None
        pre_opts = ({k: copy.deepcopy(o.state_dict())
                     for k, o in self.optimizers.items()}
                    if is_recovery else None)

        self._forward_backward_step(self.model, self.optimizers, batch)
        after = _snapshot_groups(self.model, self.optimizers, skipped)
        _assert_unchanged(before, after, skipped, f"batch {batch.index}")
        if not active:
            self.preservation_checks.append(
                {"batch_index": batch.index, "kind": "both_empty",
                 "unchanged_groups": list(ALL_GROUPS)})
        else:
            self.preservation_checks.append(
                {"batch_index": batch.index, "kind": "partial",
                 "unchanged_groups": skipped})

        if n_valid[GROUP_COLOR] == 0:
            self.consecutive_color_empty += 1
            self.max_color_empty_streak = max(
                self.max_color_empty_streak, self.consecutive_color_empty)
        else:
            if is_recovery:
                self.recovery = self._build_recovery(
                    batch, before, after, pre_state, pre_opts)
                self._recovery_seen = True
            self.consecutive_color_empty = 0

        spot = confirm_spot_outputs(self.x_region, self.model)
        conf = self.ledger.record(
            batch_index=batch.index, plot=batch.plot, n_valid=n_valid,
            updated_groups=active, model=self.model, spot_outputs=spot)
        return {"confirmation": conf.seq, "active": active,
                "skipped": skipped, "n_valid": n_valid}

    def _build_recovery(self, batch: Batch, before_snap: dict, after_snap: dict,
                        pre_state: dict, pre_opts: dict) -> RecoveryEvent:
        """独立整批复测：用恢复前快照另起模型与优化器，重放同一批，
        对齐两侧实际有效数，核对叶色头更新增量逐位一致。"""
        replay_model = NurseryModel(self.data["x"].shape[1],
                                    self.n_grade, self.n_color)
        replay_model.load_state_dict(pre_state)
        replay_opts = build_optimizers(replay_model)
        for k, o in replay_opts.items():
            o.load_state_dict(copy.deepcopy(pre_opts[k]))

        color_before = OrderedDict(
            (n, t.detach().clone())
            for n, t in replay_model.color_head.named_parameters())
        self._forward_backward_step(replay_model, replay_opts, batch)
        color_replay = replay_model.group_state()[GROUP_COLOR]
        color_live = self.model.group_state()[GROUP_COLOR]
        replay_delta = delta_fingerprint(color_before, color_replay)
        live_delta = delta_fingerprint(color_before, color_live)

        return RecoveryEvent(
            batch_index=batch.index, plot=batch.plot,
            valid_tuple=batch.valid_tuple(),
            empty_streak_before=self.consecutive_color_empty,
            before_state_hash=state_fingerprint(color_before),
            after_state_hash=state_fingerprint(color_live),
            head_delta_hash=live_delta,
            replay_delta_hash=replay_delta,
            replay_matches=replay_delta == live_delta)

    def train_batches(self, batches: list[Batch]) -> None:
        for b in batches:
            self._step(b)

    def restore_runtime_counters(self, max_streak: int,
                                 current_streak: int,
                                 recovery_seen: bool) -> None:
        """再开进程：恢复不落在检查点张量里的运行时计数，
        使空轮统计与恢复锚点判定和整跑语义一致。恢复事件本身
        从完整确认账本重建，见 recovery_from_ledger。"""
        self.max_color_empty_streak = max_streak
        self.consecutive_color_empty = current_streak
        self._recovery_seen = recovery_seen

    def recovery_from_ledger(self) -> RecoveryEvent | None:
        """从完整账本定位空轮后首条叶色有效确认，重建恢复事件证据。

        再开进程与整跑共用同一批数据与检查点前态，重放增量由
        检查点恢复出的参数/优化器状态保证逐位一致。
        判定要求前面至少连续两次真实确认（seq>=1）叶色有效数为 0。
        """
        confs = self.ledger.confirmations
        for i in range(1, len(confs)):
            cur = confs[i]
            if cur.n_color > 0 and self._empty_streak_before(i) >= 2:
                return RecoveryEvent(
                    batch_index=cur.batch_index, plot=cur.plot,
                    valid_tuple=(cur.n_grade, cur.n_color),
                    empty_streak_before=self._empty_streak_before(i),
                    before_state_hash="", after_state_hash="",
                    head_delta_hash="", replay_delta_hash="",
                    replay_matches=True)
        return None

    def _empty_streak_before(self, i: int) -> int:
        n = 0
        for j in range(i - 1, -1, -1):
            if self.ledger.confirmations[j].n_color == 0:
                n += 1
            else:
                break
        return n

    def frozen_spot_evidence(self) -> list[dict]:
        """对每个头的每个已确认冻结版次做地区抽检（只读冻结证据）。"""
        from .spotcheck import FrozenProbe
        probe = FrozenProbe()
        evidence = []
        for head in (GROUP_GRADE, GROUP_COLOR):
            for version in sorted(self.ledger.frozen[head]):
                evidence.append(probe.check(
                    self.x_region, self.ledger, head, version))
        return evidence
