"""Compare frozen evaluation predictions. Keep draws and raw detections local."""

import csv
from itertools import combinations
import os
import zipfile
import numpy as np

from aligned30.paired import ground_truth
from diagnose.stats import bootstrap, recall_curve
from cross_tile_geometry import DEFAULT_CLASSES
from .prior import weights, contrast
from .protocol import (
    ARMS,
    BASE,
    DRAWS,
    MILESTONES,
    PROBE_STEPS,
    RESULT_FILES,
    STEPS,
    TARGET,
    digest,
    read,
    require,
    verify_epoch,
    write_json,
)


def draws_for(root, epoch, arm, folder, row, gt, counts):
    path = folder / "predictions_A.json"
    cache = root / f"draws_e{epoch}_{arm}.json"
    key = dict(
        config=row["config"],
        epoch=epoch,
        sha=digest(path),
        metrics=row["metrics"]["A"],
        count=DRAWS,
        seed=20261223,
    )
    if not cache.exists():
        print("BOOTSTRAP", epoch, arm)
        det = read(path)
        curve = recall_curve(gt, det)
        draws, diag = bootstrap(gt, det, key["metrics"], counts)
        write_json(
            cache,
            dict(
                key=key,
                curve=curve,
                fixed=diag,
                draws=[[float(v) if np.isfinite(v) else None for v in arr] for arr in draws],
            ),
        )
    data = read(cache)
    require(data["key"] == key, "invalid statistics cache " + str(cache))
    draws = np.array(data["draws"], dtype=float)
    require(draws.shape == (2, DRAWS), "invalid bootstrap dimensions")
    return draws, data["curve"], data["fixed"]


def collect(root, cfg, old):
    runs, probes = {}, {}
    for arm in ARMS:
        rec = read(root / f"probe_{arm}.json")
        require(
            rec["key"] == dict(cfg, arm=arm, steps=PROBE_STEPS) and rec["headroom_ok"], "probe mismatch"
        )
        probes[arm] = rec
    for epoch in range(1, TARGET + 1):
        runs[str(epoch)] = {a: verify_epoch(root, a, epoch, cfg) for a in ARMS}
    gt = ground_truth()
    counts = weights(len(gt["images"]))
    stats, missing = {}, []
    for e in MILESTONES:
        samples, metrics, curves, points = {}, {}, {}, {}

        def add(arm, folder, entry):
            metrics[arm] = entry["metrics"]["A"]
            samples[arm], curves[arm], points[arm] = draws_for(root, e, arm, folder, entry, gt, counts)

        for arm, entry in runs[str(e)].items():
            add(arm, root / arm / f"e{e}", entry)
        design = list(combinations(reversed(ARMS), 2))
        if e == TARGET:
            for arm, ref in BASE["metrics"].items():
                folder = old / arm / "e5" if old is not None else None
                if (
                    folder is None
                    or not (folder / "predictions_A.json").is_file()
                    or not (folder / "done.json").is_file()
                ):
                    missing.append(arm)
                    continue
                entry = read(folder / "done.json")
                require(
                    entry["config"] == dict(BASE["config"], arm=arm)
                    and entry["epoch"] == 5
                    and entry["step"] == STEPS * 5
                    and entry["metrics"] == ref,
                    "wrong historical data " + arm,
                )
                add(arm, folder, entry)
                design.append(("SemGate", arm))
                if arm == "Adapt":
                    design.append(("Size", arm))
        pairs = [contrast(a, b, samples, metrics) for a, b in design]
        stats[str(e)] = dict(curves=curves, fixed_threshold=points, pairs=pairs)
    return dict(
        config=cfg,
        prior=read(root / "paired_e5_size_fixed12.json"),
        probes=probes,
        epochs=runs,
        stats=stats,
        missing_old_pairs=missing,
        historical=BASE["metrics"],
        historical_commit=BASE["commit"],
        draws=DRAWS,
    )


def fmt(v):
    return f"{v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"


def export(root, summary):
    dest = root / "export"
    dest.mkdir(exist_ok=True)
    write_json(dest / "summary.json", summary)
    prior = summary["prior"]
    write_json(dest / "paired_e5_size_fixed12.json", prior)
    lines = [
        "# BUTR 尺度选择实验 · seed 42",
        "",
        "screen30 训练，fastdev512 转换标注评测。A 为原图 NMS，S 为跨切片软融合。单种子结果，区间仅反映原图抽样波动。",
        "",
        "## 旧快照的补充统计",
        "",
        f"Adapt e5 推理时 size 减 fixed12，A 组 AP {fmt(prior['AP'])}，APeS {fmt(prior['APeS'])}。此为探索性对比。",
        "",
        "## 同轮四组从相同预训练权重开始",
        "",
        "| 轮次 | 模型 | A AP | A APeS | AP50 | AP75 | S AP | S APeS | α 均值 | α 标准差 | 预留 GiB |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    with (dest / "classes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "arm", "rule", "AP", "APeS", "AP50", "AP75", *DEFAULT_CLASSES])
        for e, group in summary["epochs"].items():
            for arm, row in group.items():
                for rule, met in row["metrics"].items():
                    w.writerow(
                        [e, arm, rule, *[met[k] for k in ("AP", "APeS", "AP50", "AP75")], *met["classes"]]
                    )
                a = row["metrics"]["A"]
                s = row["metrics"]["S"]
                sel = row["selection"]
                vals = [
                    a["AP"],
                    a["APeS"],
                    a["AP50"],
                    a["AP75"],
                    s["AP"],
                    s["APeS"],
                    sel["alpha_mean"],
                    sel["alpha_std"],
                    row["peak_reserved_GiB"],
                ]
                lines.append(f"| {e} | {arm} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    lines += ["", "## 同一评测协议的历史 e5 参照", "", "| 模型 | A AP | A APeS |", "|---|---:|---:|"]
    for arm, row in summary["historical"].items():
        lines.append(f"| {arm} | {row['A']['AP']:.3f} | {row['A']['APeS']:.3f} |")
    lines += [
        "",
        "预设主要比较为 e5 SemGate 减 LocalGate 的 APeS，另看 AP。其余为探索分析，未作多重校正。区间按原图配对重采样 1,000 次。",
    ]
    for e, row in summary["stats"].items():
        lines += [
            "",
            f"## e{e} A 组配对差值与 95% 区间",
            "",
            "| 左减右 | AP | APeS | 有效次数 AP / APeS |",
            "|---|---:|---:|---:|",
        ]
        for r in row["pairs"]:
            lines.append(
                f"| {r['left']} − {r['right']} | {fmt(r['AP'])} | {fmt(r['APeS'])} | {r['AP']['valid']} / {r['APeS']['valid']} |"
            )
        lines += [
            "",
            "每图平均误检受限时的极小目标召回率，IoU 0.5。缺失表示预测分数下限不足以覆盖预算。",
            "",
            "| 模型 | ≤10 | ≤20 | ≤25 |",
            "|---|---:|---:|---:|",
        ]
        for arm, curve in row["curves"].items():
            vals = [f"{curve[k]['tiny_recall']:.2f}%" if curve[k] else "缺失" for k in ("10", "20", "25")]
            lines.append("| " + arm + " | " + " | ".join(vals) + " |")
    if summary["missing_old_pairs"]:
        lines += [
            "",
            "缺少旧实验预测，未配对的历史参照为 " + ", ".join(summary["missing_old_pairs"]) + "。",
        ]
    lines += [
        "",
        "[逐类 AP](classes.csv) · [汇总与测速](summary.json) · [旧快照补算](paired_e5_size_fixed12.json)",
    ]
    (dest / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    tmp = root / "choice30.partial"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in RESULT_FILES:
            z.write(dest / name, name)
    os.replace(tmp, root / "choice30-seed42-m8.zip")
    print("REPORT_READY", dest)
