# 苗圃多任务训练与地区抽检（CPU / PyTorch / 全程 float64）

修复的缺陷：生长等级与叶色两个任务共享读数主干，但叶色头在没有叶色标签的
确认轮里被悄悄改动，且未确认的训练中参数提前进入抽检报告。本工程把两个头的
专用参数、优化器状态、冻结版次与抽检证据彻底隔离，按各自有效标签独立推进。

## 需求条款到实现的对应

| 需求 | 实现位置 |
| --- | --- |
| 共享读数、各自专用输出参数与优化进度 | `model.py`：`backbone` + `grade_head` + `color_head`，三个独立 SGD（各自动量缓冲） |
| 无标签头参数与自身优化状态逐位保留 | `train.py::_step`：该头优化器不被调用；`_snapshot_groups` 前后逐位 `torch.equal` 断言，优化器状态用 SHA-256 指纹比对 |
| 两头都无标签时整模型不动 | 同一函数对 `shared/grade/color` 三组全部断言；`updated_groups=[]` |
| 仅本地一边无标签，独立整批对齐复测恢复更新 | `data.py` 两策略共用同一 32 株恢复锚点（有效数 `(32,32)`）；`train.py::_build_recovery` 克隆恢复前模型+三个优化器重放，叶色头增量指纹逐位一致 |
| 连续两轮空叶色标签 | plot3/4 叶色整地块缺项（grouped 连续 8 轮空），interleaved 第 16–19 批由 plot3/4 植株构成（连续 4 轮空） |
| 相邻地块重复同一确认样例 | grouped 策略账本 `adjacent_same_confirm` 字段（如 seq 13、17、21） |
| 每次确认记录各头实际标签数、更新参数组、抽检版次 | `ledger.py::Confirmation`，61 条（初始确认 + 60 批） |
| 冻结抽检只用当时已确认的该头权重 | `ledger.py` 冻结表 `head -> version -> 权重`；`spotcheck.py::FrozenProbe` 只换装冻结头+该版次主干快照；报告指纹由 `recompute_spot_hashes` 统一经冻结证据复算回填 |
| 该区无有效更新时核上一确认版，且不妨碍另一头 | 版次只在有效标签 >0 时 +1，空轮 `color_spot_hash` 沿用上一版；生长头版次继续前进 |
| 停止再开后抽检身份/输出按确认证据复现 | `ledger.py::save/load_checkpoint`（模型+三优化器动量+冻结权重+主干快照+账本+运行时计数）；runner 断言再开与整跑账本、抽检、参数逐位一致 |
| 双精度梯度绝对偏差 ≤ 1e-9 | `gradcheck.py` 中心有限差分（eps=1e-6），全有效批 503 元素、缺标签批 435 元素，实测最大 5.93e-10 |
| 256 株 / 30 批 / 两种领取 / 两个 CPU 进程 | `data.py`；`worker.py` bench 模式每策略一个常驻进程，`runner.py` 并行成对调度 |
| 预热两次、三次实测取中位 | 常驻 worker 进程内 2 预热 + 3 实测，训练/抽检/整段分别取中位 |
| 20 秒墙钟、双进程累计常驻 ≤ 1126 MiB | runner 硬断言；实测约 4.3 秒、约 596 MiB |

## 目录

```
nursery/
  data.py        合成 256 株数据、8 地块标签缺项布置、两种 30 批领取方式
  model.py       共享主干 + 两头、参数分组、独立优化器、掩码交叉熵
  train.py       按有效标签分头步进、逐位保留断言、恢复锚点重放
  ledger.py      确认账本、冻结权重/主干快照、版次证据链、检查点
  spotcheck.py   只读冻结证据的复用探针，输出 SHA-256 指纹
  gradcheck.py   双精度有限差分梯度检验（1e-9）
  worker.py      CPU 进程：bench / full / stop / resume 四种模式
  runner.py      并行双进程编排与全部验收门禁
  acceptance.py  条款级独立断言
```

## 运行

```bash
pip install -r requirements.txt
python3 -m nursery.acceptance     # 条款级断言（约 1 秒）
python3 -m nursery.runner         # 完整验收：梯度+双进程+停止再开+门禁
```

`runner.py` 产出 `runs/summary.json` 与每策略的 bench/stop/resume 报告，
报告内 `confirmations`、`spot_evidence`、`recovery_event`、
`preservation_checks` 即每次确认的完整证据。

## 关键设计说明

1. **掩码损失**：某头无有效标签时损失为零张量、不参与反传，该头 `grad`
   为 `None`，对应优化器根本不被 `step()`，动量缓冲天然原样保留；
   保留性再用逐位断言兜底。
2. **主干更新条件**：至少一头有有效标签，共享主干才进入 `active`；
   两头皆空时三个优化器全部不调用。
3. **冻结证据链**：每个头版次映射到产生它的确认序号，主干按确认序号
   快照；抽检身份 `head@vN` 的输出完全由冻结权重决定，与训练中参数隔离。
4. **确定性**：全局 `torch.set_num_threads(1)` 与确定性算法、固定种子、
   全程 float64，三次实测与停止再开均逐位复现。
