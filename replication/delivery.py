"""One immutable, independently verifiable aggregate delivery per milestone."""

import csv
import os
import zipfile
import subprocess

from choice.protocol import read, write_json, require, digest
from choice.publish import publish
from choice.report import fmt
from cross_tile_geometry import DEFAULT_CLASSES

FROZEN = "choice30-frozen"
FIRST = "choice30-replication-seed41"
FINAL = "choice30-replication"
CENTER = "choice30-center"
NAMES = (FROZEN, FIRST, FINAL, CENTER)
FILES = ("REPORT.md", "summary.json", "classes.csv", "seed42_pairs.json")


def table(lines, title, pairs):
    lines.extend(
        [
            "",
            title,
            "",
            "| A 组左减右 | AP 差 [95% 区间] | APeS 差 [95% 区间] | 有效次数 |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in pairs:
        lines.append(
            f"| {r['left']} − {r['right']} | {fmt(r['AP'])} | {fmt(r['APeS'])} | {r['AP']['valid']} / {r['APeS']['valid']} |"
        )


def output(out, name, s):
    require(name in NAMES, "unknown stage")
    root = out / "deliveries" / name
    folder = root / "export"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "summary.json", s)
    write_json(folder / "seed42_pairs.json", s["supplement"])
    lines = [
        "# BUTR 尺度选择复验 · " + name,
        "",
        "screen30，fastdev512 转换标注。A 为原图 NMS，S 为跨切片软融合。每项区间来自同一训练种子内的原图配对重采样 1,000 次。",
        "",
        "种子 42 用于发现。新种子 41、43 单独报告。跨种子平均只作描述，未将同一开发集的多次预测当成独立样本。",
    ]
    rows = []

    def add(stage, seed, epoch, arm, metrics, selection=None):
        for g, v in metrics.items():
            rows.append(
                [
                    stage,
                    seed,
                    epoch,
                    arm,
                    g,
                    *[v[k] for k in ("AP", "APeS", "AP50", "AP75")],
                    *v["classes"],
                ]
            )
        if epoch == 5:
            a, b = metrics["A"], metrics["S"]
            alpha = (
                "—" if not selection else f"{selection['alpha_mean']:.5f} ± {selection['alpha_std']:.5f}"
            )
            lines.append(
                f"| {stage} | {seed} | {arm} | {a['AP']:.3f} | {a['APeS']:.3f} | {b['AP']:.3f} | {b['APeS']:.3f} | {alpha} |"
            )

    lines += [
        "",
        "## e5 结果",
        "",
        "| 来源 | 种子 | 组 | A AP | A APeS | S AP | S APeS | α 均值 ± 标准差 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for arm, r in s["original"].items():
        add("历史", 42, 5, arm, r)
    for mode, w in s["replay"]["modes"].items():
        add("同权重", 42, 5, mode, w["metrics"])
    for seed, v in s["runs"].items():
        for e, arms in v["epochs"].items():
            for arm, r in arms.items():
                add("训练", seed, int(e), arm, r["metrics"], r.get("selection"))
    if s.get("means"):
        lines += [
            "",
            "## 复验种子内差值",
            "",
            "| 组别 | 指标 | 41 | 43 | 新种子平均 | 42 探索 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in s["means"]:
            for k in ("AP", "APeS"):
                v = row[k]
                t = v["deltas"]
                lines.append(
                    f"| {row['left']} − {row['right']} | {k} | {t['41']:+.3f} | {t['43']:+.3f} | {v['new_seeds_mean']:+.3f} | {t['42']:+.3f} |"
                )
    table(lines, "## 冻结 LocalGate e5，仅改变推理时的 α", s["replay"]["pairs"])
    lines += [
        "",
        "native 为原门控，tile 为切片内有效位置的均值，global 为原验证集固定均值，half 为常数 0.5。global 是回顾性诊断。不同权重之间的差异不能用本表单独解释。",
    ]
    fg = s["replay"]["modes"]["native"].get("foreground", {})
    if fg:
        lines += [
            "",
            "### 目标所在位置的 α（同一目标可出现在多张切片）",
            "",
            "| 原框面积 | 切片实例 | 均值 | 标准差 | P10 / P50 / P90 |",
            "|---|---:|---:|---:|---:|",
        ]
        for group, label in [("tiny", "≤144"), ("small", "145–400"), ("larger", ">400")]:
            if group in fg:
                r = fg[group]
                q = " / ".join(f"{v:.5f}" for v in r["p10_p50_p90"])
                lines.append(f"| {label} | {r['views']} | {r['mean']:.5f} | {r['std']:.5f} | {q} |")
    table(lines, "## 种子 42 补充配对（探索性）", s["supplement"]["pairs"])
    for seed, v in s["runs"].items():
        table(lines, "## 种子 " + seed + " 的 e5 配对", v["pairs"])
    if s.get("center"):
        for seed, v in s["center"].items():
            table(lines, "## 新结构种子 " + seed, v)
    lines += [
        "",
        "## e5 极小目标召回率",
        "",
        "| 种子 | 模型 | ≤10 误检/图 | ≤20 | ≤25 |",
        "|---|---|---:|---:|---:|",
    ]
    for seed, curves in [
        ("42 发现", s["original_curves"]),
        ("42 冻结", {k: r["curve"] for k, r in s["replay"]["modes"].items() if "curve" in r}),
    ] + [(k, v["curves"]) for k, v in s["runs"].items()]:
        for arm, curve in curves.items():
            points = [
                f"{curve[b]['tiny_recall']:.2f}%" if curve[b] else "缺失" for b in ("10", "20", "25")
            ]
            lines.append("| " + seed + " | " + arm + " | " + " | ".join(points) + " |")
    for seed, v in s["runs"].items():
        rows_for_seed = [r for arms in v["epochs"].values() for r in arms.values()]
        unknown = sum(r["train_seconds"] is None for r in rows_for_seed)
        hours = sum((r["train_seconds"] or 0.0) + r["eval_seconds"] for r in rows_for_seed) / 3600
        peak = max(r["peak_reserved_GiB"] for r in rows_for_seed)
        lines.extend(
            [
                "",
                f"种子 {seed} 校验了 {len(rows_for_seed)} 个轮末快照，已记录的训练和验证时间合计 {hours:.2f} 小时，缺训练计时 {unknown} 轮，峰值预留显存 {peak:.2f} GiB。",
            ]
        )
    lines += [
        "",
        "[逐轮及逐类 AP](classes.csv) · [完整汇总与极小目标分类结果](summary.json) · [补充配对](seed42_pairs.json)",
    ]
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (folder / "classes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["stage", "seed", "epoch", "arm", "rule", "AP", "APeS", "AP50", "AP75", *DEFAULT_CLASSES]
        )
        w.writerows(rows)
    temp = root / "staging.tmp"
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in FILES:
            z.write(folder / file, file)
    os.replace(temp, root / (name + ".zip"))
    write_json(root / "ready.json", {k: digest(folder / k) for k in FILES})
    print("PACKAGE_READY", name, root / (name + ".zip"), flush=True)


def send(out, name):
    root = out / "deliveries" / name
    checks = read(root / "ready.json")
    require(checks == {k: digest(root / "export" / k) for k in FILES}, "package mismatch")
    try:
        sha = publish(root, experiment=name)
    except (subprocess.SubprocessError, ValueError, OSError) as err:
        print("SYNC_PENDING", name, type(err).__name__, root / (name + ".zip"), flush=True)
        write_json(root / "sync.json", dict(verified=False, stage=name))
        return False
    url = f"https://github.com/gq0722/soda-butr-improvements/blob/{sha}/replication_results/{name}/REPORT.md"
    write_json(root / "sync.json", dict(verified=True, branch="results/" + name, sha=sha, report=url))
    print("PUSH_VERIFIED", name, sha, url, flush=True)
    return True


def status(out):
    for name in NAMES:
        d = out / "deliveries" / name
        if (d / "ready.json").exists():
            print(name, read(d / "sync.json") if (d / "sync.json").exists() else "LOCAL_ONLY")
    for seed in sorted(out.glob("seed*-m8")):
        for arm in sorted(seed.iterdir()):
            if arm.is_dir():
                files = sorted(arm.glob("e*/progress.json"))
                if files:
                    progress = read(files[-1])
                    print(
                        seed.name,
                        arm.name,
                        "step",
                        progress["step"],
                        "of",
                        5 * 4548,
                        "evaluated",
                        len(list(arm.glob("e*/done.json"))),
                    )
