"""确认账本：每次确认实际各头标签数、参与更新的参数组、抽检版次。

关键规则（对应苗圃缺陷的修复约束）：
* 一次确认内某头没有任何有效更新时，该头版次号不前进，
  冻结抽检继续沿用上一确认版的该头权重，且不影响另一头推进；
* 冻结版只存“当时已确认的该头权重”，未确认的训练中参数永远进不了报告；
* 所有指纹按张量字节做 SHA-256，停进程再开后可逐位核对抽检身份与输出。
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .model import GROUP_GRADE, GROUP_COLOR, GROUP_SHARED, NurseryModel


def tensor_fingerprint(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def state_fingerprint(state: OrderedDict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name, t in state.items():
        h.update(name.encode("utf-8"))
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@dataclass
class Confirmation:
    seq: int                                   # 确认序号（含初始确认 0）
    batch_index: int                           # 触发确认的批次
    plot: int
    n_grade: int                               # 该确认实际生长有效标签数
    n_color: int                               # 该确认实际叶色有效标签数
    updated_groups: list[str]                  # 实际参与更新的参数组
    grade_version: int                         # 确认后生长头冻结版次
    color_version: int                         # 确认后叶色头冻结版次
    adjacent_same_confirm: bool                # 相邻地块重复同一确认样例
    grade_spot_hash: str                       # 生长头抽检输出指纹
    color_spot_hash: str                       # 叶色头抽检输出指纹（沿用版时不变）
    grade_spot_version: int
    color_spot_version: int
    backbone_hash: str                          # 该确认时刻主干权重指纹
    region_argmax: dict[str, list[int]] = field(default_factory=dict)


class Ledger:
    def __init__(self) -> None:
        # 每个头各自的版次计数：只有有效标签真正产生更新才 +1
        self.head_versions = {GROUP_GRADE: 0, GROUP_COLOR: 0}
        # 冻结权重表：head -> version -> 参数状态指纹（权重另存检查点）
        self.frozen: dict[str, dict[int, OrderedDict[str, torch.Tensor]]] = {
            GROUP_GRADE: {}, GROUP_COLOR: {}}
        # 每个头版次 -> 产生该版次的确认序号（抽检身份的证据链）
        self.version_seq: dict[str, dict[int, int]] = {
            GROUP_GRADE: {0: 0}, GROUP_COLOR: {0: 0}}
        # 每次确认时刻的主干冻结快照：seq -> backbone state
        self.backbone_snapshots: dict[int, OrderedDict[str, torch.Tensor]] = {}
        self.confirmations: list[Confirmation] = []
        # 用于识别相邻地块重复同一确认（按地块领取时同序号相邻 plot）
        self._last_plot: int | None = None
        self._last_seq: int | None = None

    def initial_freeze(self, model: NurseryModel,
                       spot_outputs: dict[str, torch.Tensor]) -> None:
        """初始确认 seq=0：两头版次均为 0，作为无更新时可核的上一版。"""
        states = model.group_state()
        for head in (GROUP_GRADE, GROUP_COLOR):
            self.frozen[head][0] = states[head]
        self.backbone_snapshots[0] = states[GROUP_SHARED]
        self.confirmations.append(Confirmation(
            seq=0, batch_index=-1, plot=-1, n_grade=0, n_color=0,
            updated_groups=[], grade_version=0, color_version=0,
            adjacent_same_confirm=False,
            grade_spot_hash=tensor_fingerprint(spot_outputs[GROUP_GRADE]),
            color_spot_hash=tensor_fingerprint(spot_outputs[GROUP_COLOR]),
            grade_spot_version=0, color_spot_version=0,
            backbone_hash=state_fingerprint(states[GROUP_SHARED]),
            region_argmax={h: spot_outputs[h].argmax(1).tolist()
                           for h in (GROUP_GRADE, GROUP_COLOR)}))

    def record(self, *, batch_index: int, plot: int,
               n_valid: dict[str, int], updated_groups: list[str],
               model: NurseryModel,
               spot_outputs: dict[str, torch.Tensor]) -> Confirmation:
        """登记一次确认；无有效更新的头冻结版次保持不动。"""
        seq = len(self.confirmations)
        if n_valid[GROUP_GRADE] > 0:
            self.head_versions[GROUP_GRADE] += 1
            self.version_seq[GROUP_GRADE][self.head_versions[GROUP_GRADE]] = seq
        if n_valid[GROUP_COLOR] > 0:
            self.head_versions[GROUP_COLOR] += 1
            self.version_seq[GROUP_COLOR][self.head_versions[GROUP_COLOR]] = seq

        gv, cv = self.head_versions[GROUP_GRADE], self.head_versions[GROUP_COLOR]
        states = model.group_state()
        # 仅在版次前进时写入新冻结权重；否则保留上一确认版
        if gv not in self.frozen[GROUP_GRADE]:
            self.frozen[GROUP_GRADE][gv] = states[GROUP_GRADE]
        if cv not in self.frozen[GROUP_COLOR]:
            self.frozen[GROUP_COLOR][cv] = states[GROUP_COLOR]
        # 主干每确认固化一次，供该版次抽检复算使用
        self.backbone_snapshots[seq] = states[GROUP_SHARED]

        adjacent = (self._last_plot is not None and plot >= 0
                    and plot == self._last_plot + 1
                    and self._last_seq == seq - 1)
        self._last_plot, self._last_seq = plot, seq

        # 无有效更新的头：版次不前进，抽检指纹沿用上一确认版，
        # 绝不把训练中（未确认）的输出写进报告。
        prev = self.confirmations[-1]
        grade_spot_hash = (tensor_fingerprint(spot_outputs[GROUP_GRADE])
                           if n_valid[GROUP_GRADE] > 0
                           else prev.grade_spot_hash)
        color_spot_hash = (tensor_fingerprint(spot_outputs[GROUP_COLOR])
                           if n_valid[GROUP_COLOR] > 0
                           else prev.color_spot_hash)

        conf = Confirmation(
            seq=seq, batch_index=batch_index, plot=plot,
            n_grade=n_valid[GROUP_GRADE], n_color=n_valid[GROUP_COLOR],
            updated_groups=list(updated_groups),
            grade_version=gv, color_version=cv,
            adjacent_same_confirm=adjacent,
            grade_spot_hash=grade_spot_hash,
            color_spot_hash=color_spot_hash,
            grade_spot_version=gv, color_spot_version=cv,
            backbone_hash=state_fingerprint(states[GROUP_SHARED]),
            region_argmax={h: spot_outputs[h].argmax(1).tolist()
                           for h in (GROUP_GRADE, GROUP_COLOR)})
        self.confirmations.append(conf)
        return conf

    def backbone_for_version(self, head: str, version: int
                             ) -> OrderedDict[str, torch.Tensor]:
        """取某头某冻结版次产生时刻的主干快照。"""
        return self.backbone_snapshots[self.version_seq[head][version]]

    def recompute_spot_hashes(self, x_region: torch.Tensor) -> None:
        """训练收尾：对每条确认记录，用其登记的冻结版次复算抽检指纹并回填。

        复算走与地区抽检完全相同的冻结证据路径（冻结头 + 该版次主干快照），
        从而保证报告里的指纹只能来自当时已确认的该头权重。
        """
        from .spotcheck import FrozenProbe
        probe = FrozenProbe()
        for conf in self.confirmations:
            g_ev = probe.check(
                x_region, self, GROUP_GRADE, conf.grade_version)
            c_ev = probe.check(
                x_region, self, GROUP_COLOR, conf.color_version)
            conf.grade_spot_hash = g_ev["output_hash"]
            conf.color_spot_hash = c_ev["output_hash"]
            conf.grade_spot_version = conf.grade_version
            conf.color_spot_version = conf.color_version

    def frozen_state(self, head: str, version: int
                     ) -> OrderedDict[str, torch.Tensor]:
        return self.frozen[head][version]

    def to_json(self) -> list[dict]:
        return [asdict(c) for c in self.confirmations]

    def save_checkpoint(self, path: str | Path, model: NurseryModel,
                        optimizers: dict, epoch: int, batch_cursor: int,
                        rng_state: torch.Tensor,
                        runtime: dict | None = None) -> None:
        """完整断点：模型参数、三个优化器（含动量状态）、账本冻结权重、游标。"""
        payload = {
            "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
            "head_versions": self.head_versions,
            "version_seq": self.version_seq,
            "frozen": {h: {str(v): st for v, st in vers.items()}
                       for h, vers in self.frozen.items()},
            "backbone_snapshots": {str(k): v
                                   for k, v in self.backbone_snapshots.items()},
            "confirmations": self.to_json(),
            "epoch": epoch, "batch_cursor": batch_cursor,
            "rng_state": rng_state,
            "runtime": runtime or {},
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path, model: NurseryModel,
                        optimizers: dict) -> tuple[int, int, torch.Tensor, dict]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        for k, opt in optimizers.items():
            opt.load_state_dict(payload["optimizers"][k])
        self.head_versions = payload["head_versions"]
        self.version_seq = {
            h: {int(v): s for v, s in vers.items()}
            for h, vers in payload["version_seq"].items()}
        self.frozen = {
            h: {int(v): st for v, st in vers.items()}
            for h, vers in payload["frozen"].items()}
        self.backbone_snapshots = {
            int(k): v for k, v in payload["backbone_snapshots"].items()}
        self.confirmations = [Confirmation(**c) for c in payload["confirmations"]]
        self._last_plot = self.confirmations[-1].plot
        self._last_seq = self.confirmations[-1].seq
        return payload["epoch"], payload["batch_cursor"], payload["rng_state"], \
            payload.get("runtime", {})


def write_report(path: str | Path, report: dict) -> None:
    Path(path).write_text(json.dumps(report, indent=2, sort_keys=True),
                          encoding="utf-8")
