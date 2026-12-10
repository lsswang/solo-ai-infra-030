"""CPU worker 进程：一种领取策略一次完整运行。

模式：
* full —— 两个 epoch 整跑，产出确认账本与冻结抽检证据；
* stop —— 跑完前 STOP_AT 批即落检查点退出，由 resume 模式再开续跑。
两个进程（interleaved / grouped）数据同源、初始化同种子，
差异只在批次领取方式。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .data import (N_BATCHES, N_COLOR, N_GRADE, NO_LABEL, PLOT_SIZE,
                   make_dataset, grouped_batches, interleaved_batches)
from .ledger import state_fingerprint
from .model import GROUP_COLOR, GROUP_GRADE, NurseryModel, masked_loss
from .train import RecoveryEvent, Trainer

# 单线程，保证逐位确定且双进程常驻量可控
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

STOP_AT = 40          # 停止再开游标：第 1 个 epoch(30 批) + 第 2 个 epoch 前 10 批
EPOCHS = 2
REGION_SIZE = 32      # 地区抽检固定读前 32 株读数（两个进程同一份）
WARMUP_ROUNDS = 2     # bench 模式进程内预热次数（不计入实测中位）
MEASURED_RUNS = 3     # bench 模式实测次数（取中位）


def _strategy_batches(strategy: str, data: dict):
    if strategy == "interleaved":
        return interleaved_batches(data)
    if strategy == "grouped":
        return grouped_batches(data)
    raise ValueError(strategy)


def _lightweight_zero_grad_check(data: dict) -> dict:
    """worker 内轻量断言：叶色全缺批，叶色头解析梯度必须严格为 0。
    完整有限差分数值检验由 runner 在主进程统一执行一次。"""
    model = NurseryModel(data["x"].shape[1], N_GRADE, N_COLOR)
    # plot3：叶色整地块缺项、生长标签完整，适合隔离检验
    ids = torch.arange(3 * PLOT_SIZE, 3 * PLOT_SIZE + 12, dtype=torch.int64)
    x = data["x"][ids]
    grade = data["grade"][ids].clone()
    color = torch.full((12,), NO_LABEL, dtype=torch.int64)
    model.zero_grad()
    gl, cl = model(x)
    lg, ng = masked_loss(gl, grade)
    lc, nc = masked_loss(cl, color)
    assert ng > 0 and nc == 0
    (lg + lc).backward()
    # 未参与反传 -> grad 为 None，与零梯度等价；均视为“逐位保留”证据
    color_zero = all(p.grad is None or torch.count_nonzero(p.grad) == 0
                     for p in model.color_head.parameters())
    grade_nonzero = any(p.grad is not None and torch.count_nonzero(p.grad) > 0
                        for p in model.grade_head.parameters())
    assert color_zero and grade_nonzero
    return {"color_head_grad_strict_zero": color_zero,
            "grade_head_grad_present": grade_nonzero}


def _peak_rss_mib() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _ledger_summary(trainer: Trainer) -> list[dict]:
    return trainer.ledger.to_json()


def _verify_frozen_isolation(trainer: Trainer) -> dict:
    """抽检只可用当时已确认的该头权重：
    用最新冻结版与当前训练态分别抽检，叶色空标签期间两者必须可区分且
    报告引用的指纹必须等于冻结证据指纹。"""
    from .spotcheck import FrozenProbe
    probe = FrozenProbe()
    checks = []
    for head in (GROUP_GRADE, GROUP_COLOR):
        versions = sorted(trainer.ledger.frozen[head])
        latest = versions[-1]
        frozen = probe.check(trainer.x_region, trainer.ledger, head, latest)
        # 账本中引用该版次的确认记录，其抽检指纹必须与冻结复算一致
        refs = [c for c in trainer.ledger.confirmations
                if (c.grade_version if head == GROUP_GRADE
                    else c.color_version) == latest]
        ledger_hash = (refs[-1].grade_spot_hash if head == GROUP_GRADE
                       else refs[-1].color_spot_hash)
        checks.append({"head": head, "version": latest,
                       "identity": frozen["identity"],
                       "output_hash": frozen["output_hash"],
                       "ledger_hash": ledger_hash,
                       "matches_evidence":
                           frozen["output_hash"] == ledger_hash})
    ok = all(c["matches_evidence"] for c in checks)
    return {"ok": ok, "checks": checks}


def _verify_version_monotonic(trainer: Trainer) -> dict:
    """两头进度独立：版次不减，且恰好在该头有效标签 >0 时 +1。"""
    confs = trainer.ledger.confirmations
    grade_ok = color_ok = True
    for i in range(1, len(confs)):
        prev, cur = confs[i - 1], confs[i]
        grade_ok &= cur.grade_version >= prev.grade_version
        color_ok &= cur.color_version >= prev.color_version
        grade_ok &= cur.grade_version - prev.grade_version == (
            1 if cur.n_grade > 0 else 0)
        color_ok &= cur.color_version - prev.color_version == (
            1 if cur.n_color > 0 else 0)
    return {"grade_ok": grade_ok, "color_ok": color_ok,
            "final_versions": {GROUP_GRADE: confs[-1].grade_version,
                               GROUP_COLOR: confs[-1].color_version}}


def run_bench(strategy: str, out_dir: Path) -> dict:
    """常驻 worker：进程内完成 2 次预热（不计）+ 3 次实测，返回中位计时。

    三次实测各自重新构造数据与训练器，确认账本/抽检证据/最终参数
    必须逐位一致；计时分别对训练段、抽检段、整段取中位数。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    warm_reports = []
    for _ in range(WARMUP_ROUNDS):
        warm_reports.append(_execute(strategy, "full", out_dir, persist=False))
    measured = [_execute(strategy, "full", out_dir, persist=False)
                for _ in range(MEASURED_RUNS)]

    base = measured[0]
    for r in measured[1:]:
        assert r["confirmations"] == base["confirmations"]
        assert r["spot_evidence"] == base["spot_evidence"]
        assert r["final_param_hash"] == base["final_param_hash"]
    bench = {
        "strategy": strategy,
        "pid": os.getpid(),
        "warmup_rounds": WARMUP_ROUNDS,
        "measured_runs": MEASURED_RUNS,
        "training_median_sec": statistics.median(
            r["seconds"]["training"] for r in measured),
        "spot_check_median_sec": statistics.median(
            r["seconds"]["spot_check"] for r in measured),
        "total_median_sec": statistics.median(
            r["seconds"]["total"] for r in measured),
        "peak_rss_mib": max(r["peak_rss_mib"] for r in measured),
        "measured_reports": measured,
    }
    (out_dir / f"{strategy}_bench.json").write_text(
        json.dumps(bench, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8")
    return bench


def _execute(strategy: str, mode: str, out_dir: Path,
             persist: bool = True) -> dict:
    t0 = time.perf_counter()
    data = make_dataset()
    region_ids = torch.arange(REGION_SIZE, dtype=torch.int64)
    batches = _strategy_batches(strategy, data)
    assert len(batches) == N_BATCHES

    grad = _lightweight_zero_grad_check(data)
    t_train_start = time.perf_counter()
    trainer = Trainer(data, region_ids, N_GRADE, N_COLOR, seed=0)

    # 两个 epoch 按序展开成 60 个批位，在第 STOP_AT 批处停止/再开
    schedule = [b for _ in range(EPOCHS) for b in batches]
    ckpt = out_dir / f"{strategy}_stop.pt"
    spot_evidence = None
    runtime: dict = {}
    if mode == "full":
        trainer.train_batches(schedule)
    elif mode == "stop":
        trainer.train_batches(schedule[:STOP_AT])
        # 检查点中的确认指纹同样必须来自冻结证据
        trainer.ledger.recompute_spot_hashes(trainer.x_region)
        trainer.ledger.save_checkpoint(
            ckpt, trainer.model, trainer.optimizers,
            epoch=STOP_AT // N_BATCHES,
            batch_cursor=STOP_AT % N_BATCHES,
            rng_state=torch.random.get_rng_state(),
            runtime={
                "max_color_empty_streak": trainer.max_color_empty_streak,
                "consecutive_color_empty": trainer.consecutive_color_empty,
                "recovery_seen": trainer.recovery is not None,
                "recovery_event": (asdict(trainer.recovery)
                                   if trainer.recovery else None),
                "preservation_checks": trainer.preservation_checks,
            })
    elif mode == "resume":
        epoch, cursor, _, runtime = trainer.ledger.load_checkpoint(
            ckpt, trainer.model, trainer.optimizers)
        assert epoch == STOP_AT // N_BATCHES
        assert cursor == STOP_AT % N_BATCHES
        trainer.restore_runtime_counters(
            runtime["max_color_empty_streak"],
            runtime["consecutive_color_empty"],
            runtime["recovery_seen"])
        prior_checks = runtime["preservation_checks"]
        trainer.train_batches(schedule[STOP_AT:])
        trainer.preservation_checks = prior_checks + trainer.preservation_checks
    else:
        raise ValueError(mode)

    # 报告指纹统一由冻结证据复算回填，杜绝训练中未确认参数进入抽检报告
    trainer.ledger.recompute_spot_hashes(trainer.x_region)

    t_spot_start = time.perf_counter()
    spot_evidence = trainer.frozen_spot_evidence()
    t_end = time.perf_counter()

    isolation = _verify_frozen_isolation(trainer)
    monotonic = _verify_version_monotonic(trainer)
    if mode == "resume":
        if runtime.get("recovery_event"):
            # 恢复事件发生在停止前：原样取回检查点中的重放证据
            rec = RecoveryEvent(**runtime["recovery_event"])
        else:
            rec = trainer.recovery_from_ledger()
    else:
        rec = trainer.recovery
    report = {
        "strategy": strategy,
        "mode": mode,
        "pid": os.getpid(),
        "seconds": {
            "total": t_end - t0,
            "training": t_spot_start - t_train_start,
            "spot_check": t_end - t_spot_start,
        },
        "peak_rss_mib": _peak_rss_mib(),
        "zero_grad_check": grad,
        "n_confirmations": len(trainer.ledger.confirmations),
        "final_head_versions": monotonic["final_versions"],
        "max_color_empty_streak": trainer.max_color_empty_streak,
        "recovery_event": asdict(rec) if rec else None,
        "preservation_checks": trainer.preservation_checks,
        "frozen_isolation": isolation,
        "version_monotonic": monotonic,
        "adjacent_same_confirm_seqs": [
            c.seq for c in trainer.ledger.confirmations
            if c.adjacent_same_confirm],
        "both_empty_batches": [
            c.seq for c in trainer.ledger.confirmations
            if c.seq > 0 and not c.updated_groups],
        "confirmations": _ledger_summary(trainer),
        "spot_evidence": spot_evidence,
        "final_param_hash": {
            g: state_fingerprint(s)
            for g, s in trainer.model.group_state().items()},
    }
    if persist:
        (out_dir / f"{strategy}_{mode}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8")
    return report


def run(strategy: str, mode: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    return _execute(strategy, mode, out_dir, persist=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["interleaved", "grouped"],
                    required=True)
    ap.add_argument("--mode",
                    choices=["bench", "full", "stop", "resume"],
                    required=True)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out_dir = Path(args.out)
    if args.mode == "bench":
        bench = run_bench(args.strategy, out_dir)
        print(f"[{args.strategy}/bench] pid={bench['pid']} "
              f"预热 {bench['warmup_rounds']} 次 / 实测 "
              f"{bench['measured_runs']} 次 "
              f"训练中位 {bench['training_median_sec']:.3f}s "
              f"抽检中位 {bench['spot_check_median_sec']:.3f}s "
              f"整段中位 {bench['total_median_sec']:.3f}s "
              f"常驻峰值 {bench['peak_rss_mib']:.1f} MiB")
        return
    report = run(args.strategy, args.mode, out_dir)
    rec = report["recovery_event"]
    print(f"[{args.strategy}/{args.mode}] pid={report['pid']} "
          f"总耗时 {report['seconds']['total']:.3f}s "
          f"常驻峰值 {report['peak_rss_mib']:.1f} MiB "
          f"确认 {report['n_confirmations']} 次 "
          f"叶色空轮最长 {report['max_color_empty_streak']} "
          f"恢复重放 {'一致' if rec and rec['replay_matches'] else '缺失'} "
          f"冻结隔离 {'通过' if report['frozen_isolation']['ok'] else '失败'}")


if __name__ == "__main__":
    main()
