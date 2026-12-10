"""总控流程：两个 CPU 常驻进程并行，预热两次、三次实测取中位。

进程拓扑（合计 6 个短命子进程，任意时刻最多 2 个并行）：
* bench 阶段：interleaved / grouped 各一个常驻 worker，
  进程内完成 2 次预热 + 3 次实测，输出中位计时与逐位一致的三份报告；
* 停止再开：两策略各起一个 stop 进程落检查点，再各起一个 resume 进程续跑。

验收门禁：
* 双精度有限差分梯度绝对偏差 <= 1e-9；
* 三次实测训练 / 抽检耗时分别取中位数；全流程墙钟 <= 20 秒；
* 并行两进程峰值常驻累计 <= 1126 MiB；
* 同策略三次实测确认账本、冻结抽检身份与输出逐位一致；
* 停止再开后账本、抽检证据、最终参数与整跑逐位一致；
* 叶色连续两轮空标签期间版次与抽检指纹冻结，另一头照常推进；
* 两种领取方式的首条恢复批有效数对齐，恢复重放逐位一致。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from .gradcheck import TOL, check_gradients

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
STRATEGIES = ("interleaved", "grouped")
WALL_BUDGET_SEC = 20.0
RSS_BUDGET_MIB = 1126.0


def _spawn_parallel(jobs: list[tuple[str, str, str]]) -> list[dict]:
    """并行启动 (strategy, mode, tag) 作业，全部成功后返回各自报告路径。"""
    procs, metas = [], []
    for strategy, mode, tag in jobs:
        out = RUNS / tag
        out.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen(
            [sys.executable, "-m", "nursery.worker",
             "--strategy", strategy, "--mode", mode, "--out", str(out)],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        procs.append(p)
        metas.append((strategy, mode, out))
    reports = []
    for p, (strategy, mode, out) in zip(procs, metas):
        stdout, _ = p.communicate()
        if p.returncode != 0:
            print(stdout)
            raise SystemExit(f"worker {strategy}/{mode} 失败 rc={p.returncode}")
        print(stdout.strip())
        suffix = "bench" if mode == "bench" else mode
        reports.append(json.loads(
            (out / f"{strategy}_{suffix}.json").read_text()))
    return reports


def _check_streak_ledger(report: dict) -> None:
    """空标签轮：叶色版次/抽检指纹冻结，生长头版次继续前进。"""
    confs = report["confirmations"]
    assert report["max_color_empty_streak"] >= 2, \
        "未构造出连续两轮叶色空标签"
    run, best = 0, 0
    for i in range(1, len(confs)):
        if confs[i]["n_color"] == 0 and confs[i - 1]["n_color"] == 0:
            run += 1
            best = max(best, run)
            assert confs[i]["color_version"] == confs[i - 1]["color_version"]
            assert (confs[i]["color_spot_hash"]
                    == confs[i - 1]["color_spot_hash"])
            assert (confs[i]["color_spot_version"]
                    == confs[i - 1]["color_spot_version"])
        else:
            run = 0
    assert best >= 1, "账本中找不到相邻两次叶色空确认"


def _check_report_invariants(report: dict, strategy: str) -> None:
    assert report["frozen_isolation"]["ok"], "冻结抽检引用了非确认权重"
    assert all(report["version_monotonic"][k]
               for k in ("grade_ok", "color_ok"))
    rec = report["recovery_event"]
    assert rec is not None and rec["replay_matches"], "恢复批重放未逐位复现"
    assert rec["empty_streak_before"] >= 2
    assert all("unchanged_groups" in c
               for c in report["preservation_checks"])
    assert any(c["kind"] == "partial" and c["unchanged_groups"]
               for c in report["preservation_checks"])
    _check_streak_ledger(report)
    if strategy == "grouped":
        assert report["adjacent_same_confirm_seqs"], "缺少相邻地块重复确认样例"
        assert report["both_empty_batches"], "缺少两头皆空批次"
        for c in report["confirmations"]:
            if c["n_grade"] == 0 and c["n_color"] == 0:
                assert c["updated_groups"] == []


def main() -> int:
    RUNS.mkdir(exist_ok=True)
    wall_start = time.perf_counter()

    # 1) 双精度梯度数值检验（主进程一次，覆盖全部参数元素）
    grad = check_gradients()
    for case, r in grad.items():
        assert r["max_abs_deviation"] <= TOL
        print(f"[gradcheck/{case}] {r['checked_elements']} 个参数元素 "
              f"最大绝对偏差 {r['max_abs_deviation']:.3e} <= 1e-9")

    # 2) 两个常驻 worker 并行：各做 2 预热 + 3 实测
    benches = _spawn_parallel(
        [(s, "bench", f"bench_{s}") for s in STRATEGIES])
    bench_by_strategy = {b["strategy"]: b for b in benches}

    full_by_strategy: dict[str, dict] = {}
    for s in STRATEGIES:
        b = bench_by_strategy[s]
        reports = b["measured_reports"]
        for r in reports:
            _check_report_invariants(r, s)
        base = reports[0]
        for r in reports[1:]:
            assert r["confirmations"] == base["confirmations"], \
                f"{s}: 确认账本在重复运行间不一致"
            assert r["spot_evidence"] == base["spot_evidence"], \
                f"{s}: 抽检身份/输出不可复现"
            assert r["final_param_hash"] == base["final_param_hash"]
        full_by_strategy[s] = base

    # 3) 两种领取方式：恢复锚点有效数对齐
    anchors = {s: full_by_strategy[s]["recovery_event"]["valid_tuple"]
               for s in STRATEGIES}
    assert anchors["interleaved"] == anchors["grouped"], anchors
    print(f"[recovery] 两策略首条恢复批有效数对齐: {anchors['grouped']}")

    # 4) 停止再开：两策略并行 stop，再并行 resume
    _spawn_parallel([(s, "stop", f"stop_{s}") for s in STRATEGIES])
    resumed_reports = _spawn_parallel(
        [(s, "resume", f"stop_{s}") for s in STRATEGIES])
    for r in resumed_reports:
        _check_report_invariants(r, r["strategy"])
        full = full_by_strategy[r["strategy"]]
        assert r["confirmations"] == full["confirmations"], \
            f"{r['strategy']}: 再开后确认账本与整跑不一致"
        assert r["spot_evidence"] == full["spot_evidence"], \
            f"{r['strategy']}: 再开后抽检身份/输出与确认证据不符"
        assert r["final_param_hash"] == full["final_param_hash"], \
            f"{r['strategy']}: 再开后最终参数与整跑不一致"
        assert r["final_head_versions"] == full["final_head_versions"]

    # 5) 耗时中位与常驻量门禁（按并行两进程累计峰值核算）
    rss_pairs = {
        "bench": [bench_by_strategy[s]["peak_rss_mib"] for s in STRATEGIES],
        "stop": [json.loads((RUNS / f"stop_{s}" / f"{s}_stop.json")
                            .read_text())["peak_rss_mib"]
                 for s in STRATEGIES],
        "resume": [r["peak_rss_mib"] for r in resumed_reports],
    }
    combined_rss = max(sum(v) for v in rss_pairs.values())
    wall = time.perf_counter() - wall_start

    summary = {s: {
        "training_median_sec":
            bench_by_strategy[s]["training_median_sec"],
        "spot_check_median_sec":
            bench_by_strategy[s]["spot_check_median_sec"],
        "total_median_sec":
            bench_by_strategy[s]["total_median_sec"],
        "peak_rss_mib": bench_by_strategy[s]["peak_rss_mib"],
    } for s in STRATEGIES}

    result = {
        "gradient_check": grad,
        "strategy_medians": summary,
        "rss_pairs_by_phase": rss_pairs,
        "combined_peak_rss_mib": combined_rss,
        "rss_budget_mib": RSS_BUDGET_MIB,
        "orchestration_wall_sec": wall,
        "wall_budget_sec": WALL_BUDGET_SEC,
        "recovery_anchor_valid_counts": anchors,
        "pass": False,
    }
    assert combined_rss <= RSS_BUDGET_MIB, \
        f"两进程累计常驻 {combined_rss:.1f} 超限"
    assert wall <= WALL_BUDGET_SEC, f"墙钟 {wall:.2f}s 超 20s 预算"
    result["pass"] = True
    (RUNS / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ 验收汇总 ================")
    for s in STRATEGIES:
        m = summary[s]
        print(f"{s:>11}: 训练中位 {m['training_median_sec']:.3f}s | "
              f"抽检中位 {m['spot_check_median_sec']:.3f}s | "
              f"峰值常驻 {m['peak_rss_mib']:.1f} MiB")
    print(f"并行两进程累计常驻峰值 {combined_rss:.1f} / "
          f"{RSS_BUDGET_MIB:.0f} MiB")
    print(f"总墙钟 {wall:.2f} / {WALL_BUDGET_SEC:.0f} s")
    print("全部断言通过：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
