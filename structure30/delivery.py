"""Small, cumulative, immutable stage reports; only four aggregate files may leave the machine."""

import csv
import os
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from choice.publish import publish
from cross_tile_geometry import DEFAULT_CLASSES
from soda_formal.data import require, digest
from soda_formal.train import write_json
from .plan import STAGES, FILES, PREFIX, ROOT, SEEDS, read, jobs


def code_head():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def forecast(probes):
    # Upper/lower planning bounds, never advertised as a deadline guarantee.
    from .plan import REPLAY, EXTRA

    estimates = {}
    low = 0.0
    high = 0.0
    for stage in STAGES:
        for _, arm, e in jobs(stage):
            rec = probes["R" if arm == "R" else "ABC"]
            a, b = rec["planning_minutes"]
            low += a
            high += b
            if e == 5:
                n = len(REPLAY.get(arm, ()))
                low += n * 3 + 1
                high += n * 6 + 4
        if stage in EXTRA:
            for arm in EXTRA[stage]:
                rec = probes["R" if arm == "R" else "ABC"]
                minutes = rec["seconds_per_tile"] * 109126 / 60
                low += len(SEEDS) * (minutes * 1.05 + 4)
                high += len(SEEDS) * (minutes * 1.4 + 15)
        estimates[stage] = [round(low / 60, 2), round(high / 60, 2)]
    return estimates


def folder(out, stage):
    require(stage in STAGES, "unknown stage")
    return out / "deliveries" / stage


def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def interval(m):
    a, b = m["ci95"]
    return f"{m['delta']:+.3f} [{a:+.3f}, {b:+.3f}]"


def summarize(lines, title, tables, means):
    lines.extend(
        [
            "",
            "## " + title,
            "",
            "差值为左组减右组。方括号为同一训练种子下按原图配对的 95% 区间，未做多重比较校正。",
            "",
            "|种子|轮次|比较|ΔAP|ΔAPeS|有效抽样 AP / APeS|",
            "|---:|---:|---|---:|---:|---:|",
        ]
    )
    recalls = []
    for seed, epochs in tables.items():
        for e, detail in epochs.items():
            for p in detail["pairs"]:
                a, b = p["left"], p["right"]
                lines.append(
                    f"|{seed}|{e}|{a} − {b}|{interval(p['AP'])}|{interval(p['APeS'])}|{p['AP']['valid']} / {p['APeS']['valid']}|"
                )
                if (a, b) in (
                    ("ABC", "R"),
                    ("ABC", "ABC_off"),
                    ("C", "C_off"),
                    ("C", "C_self"),
                    ("ABC", "ABC_self"),
                ) and p.get("matched20"):
                    for name, r in p["matched20"].items():
                        recalls.append(
                            f"|{seed}|{e}|{a} − {b}|{name}|{r['n']}|{r['left_only']}|{r['right_only']}|{fmt(r['delta_recall_pp'])}|"
                        )
    if means:
        lines.extend(
            [
                "",
                "### 相同轮次的两个种子",
                "",
                "仅作描述。两个种子未合并为一个大样本。",
                "",
                "|轮次|比较|ΔAP 44 / 45|均值|ΔAPeS 44 / 45|均值|",
                "|---:|---|---:|---:|---:|---:|",
            ]
        )
        for e, values in means.items():
            for r in values:
                cells = [f"|{e}|{r['left']} − {r['right']}|"]
                for name in ("AP", "APeS"):
                    a, b = r[name]["deltas"]
                    cells.append(f"{a:+.3f} / {b:+.3f}|{r[name]['mean']:+.3f}|")
                lines.append("".join(cells))
    if recalls:
        lines.extend(
            [
                "",
                "### 邻片可见性与极小目标召回",
                "",
                "采用每图平均误检不超过 20 的工作点，阈值按各模型分数单独计算。先做完整匹配，再对每个原图目标只计一次。visible 仅表示同批邻片覆盖至少一个可见中心。没有达到预算的组保留为空。",
                "",
                "|种子|轮次|比较|子集|目标数|仅左命中|仅右命中|召回差 pp|",
                "|---:|---:|---|---|---:|---:|---:|---:|",
                *recalls,
            ]
        )
    factors = [
        (s, e, k, v)
        for s, epochs in tables.items()
        for e, r in epochs.items()
        for k, v in r.get("factorial", {}).items()
    ]
    if factors:
        lines.extend(
            [
                "",
                "### 八组合的主效应和交互效应",
                "",
                "主效应平均了其余两模块的四种开关状态。双因素交互为差中差，三因素为两组差中差之差。",
                "",
                "|种子|轮次|项|ΔAP|ΔAPeS|",
                "|---:|---:|---|---:|---:|",
            ]
        )
        for seed, e, key, r in factors:
            lines.append(
                f"|{seed}|{e}|{key}|{interval(r['AP'])}|{interval(r['APeS'])}|"
            )


def markdown(s, paired):
    lines = [
        f"# 交通小目标结构验证 · {s['stage']}",
        "",
        f"代码提交 {s['source_sha']}。当前阶段已完整生成，未列出的后续阶段不作推断。",
        "",
        "固定 3,344 张训练原图。R 为重新训练的 BUTR-S。A 为语义与尺度联合写回，B 为逐层分类和定位分流，C 为跨切片查询交互。Aux 仅保留 A 的辅助监督。",
        "",
        "主比较为 e5 的 ABC − R。主指标用原图 NMS 规则 A 的 AP，极小目标 APeS 为关键次指标。规则 S 单列。均为转换标签评测，未使用官方忽略区域。e1、e3 仅供观察收敛。",
        "",
        "同权重干预中，off 关闭跨片读取，self 用本片特征替换邻片内容，flat 把尺度路由固定在 12 像素，uniform 令类别投影输入均匀，noside 清除有符号边界差分。干预只说明模型依赖，结构贡献还需看独立训练。",
        "",
        "## 开发集 512 张原图",
        "",
        "|种子|模型|轮次|AP|APeS|AP50|AP75|S AP|S APeS|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if s.get("probes"):
        lines[4:4] = [
            "## 真实训练测速",
            "",
            "|模型|秒 / 更新|峰值分配 GiB|峰值预留 GiB|单轮估计 分钟|",
            "|---|---:|---:|---:|---:|",
            *[
                f"|{name}|{p['seconds_per_update']:.4f}|{p['allocated_GiB']:.2f}|{p['reserved_GiB']:.2f}|{p['planning_minutes'][0]:.1f}–{p['planning_minutes'][1]:.1f}|"
                for name, p in s["probes"].items()
            ],
            "",
            "累计时间估算以小时为单位，详见 summary.json 的 forecast_hours。实际以恢复、评测和服务器负载为准。",
            "",
        ]
    for r in s["records"]:
        a, b = r["metrics"]["A"], r["metrics"]["S"]
        lines.append(
            f"|{r['seed']}|{r['arm']}|{r['epoch']}|"
            + "|".join(
                fmt(x)
                for x in [a["AP"], a["APeS"], a["AP50"], a["AP75"], b["AP"], b["APeS"]]
            )
            + "|"
        )
    summarize(lines, "开发集配对统计", paired["fastdev"], paired["means"])
    if paired["validation"]:
        val = paired["validation"]
        lines.extend(
            [
                "",
                "## 5,017 张验证原图复核",
                "",
                "56,050 个目标，其中 5,266 个极小目标。相同 e5 快照，无参数搜索，只使用规则 A。",
                "",
                "|种子|模型|AP|APeS|AP50|AP75|",
                "|---:|---|---:|---:|---:|---:|",
            ]
        )
        for seed, epochs in val["results"].items():
            for a, r in epochs["5"]["arms"].items():
                lines.append(
                    f"|{seed}|{a}|"
                    + "|".join(
                        fmt(r["metrics"][k]) for k in ("AP", "APeS", "AP50", "AP75")
                    )
                    + "|"
                )
        summarize(lines, "大验证集配对统计", val["results"], val["means"])
    lines.extend(
        [
            "",
            "## 复核说明",
            "",
            "每次重复抽取原图，用同一抽样索引比较两组。训练随机性仍需更多种子检验。探测速度和显存、参数量、断点摘要、分层召回、逐类 AP 及各自校验值见同目录 JSON 与 CSV。原始预测、抽样明细与权重均保留在服务器。",
            "",
        ]
    )
    return "\n".join(lines)


def tabulate(path, records, validation):
    with path.open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        fields = ["AP", "APeS", "AP50", "AP75"]
        writer.writerow(
            [
                "split",
                "seed",
                "arm",
                "epoch",
                "rule",
                *fields,
                *DEFAULT_CLASSES,
                "snapshot_sha256",
                "prediction_sha256",
            ]
        )
        for r in records:
            for rule, values in r["metrics"].items():
                writer.writerow(
                    [
                        "fastdev512",
                        r["seed"],
                        r["arm"],
                        r["epoch"],
                        rule,
                        *[values[k] for k in fields],
                        *values["classes"],
                        r["snapshot_sha256"],
                        r["prediction_sha256"][rule],
                    ]
                )
        if validation:
            for s, r in validation["results"].items():
                for name, x in r["5"]["arms"].items():
                    values = x["metrics"]
                    writer.writerow(
                        [
                            "val5017",
                            s,
                            name,
                            5,
                            "A",
                            *[values[k] for k in fields],
                            *values["classes"],
                            x["key"]["snapshot_sha256"],
                            x["prediction_sha256"],
                        ]
                    )


def package(out, stage, summary, paired):
    root = folder(out, stage)
    export = root / "export"
    export.mkdir(exist_ok=True, parents=True)
    require(not (root / "ready.json").exists(), "already published locally")
    write_json(export / "summary.json", summary)
    write_json(export / "paired.json", paired)
    tabulate(export / "metrics.csv", summary["records"], paired["validation"])
    (export / "REPORT.md").write_text(markdown(summary, paired), encoding="utf8")
    name = "struct30-" + stage
    temp = root / (name + ".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
        for file in FILES:
            p = export / file
            require(
                not p.is_symlink() and p.stat().st_size < 5 * 1024**2,
                "oversized or linked report",
            )
            z.write(p, file)
    os.replace(temp, root / (name + ".zip"))
    write_json(
        root / "ready.json",
        dict(
            stage=stage,
            source_sha=summary["source_sha"],
            files={f: digest(export / f) for f in FILES},
            zip=digest(root / (name + ".zip")),
        ),
    )
    print("STAGE_READY", stage)


def verify(out, stage):
    root = folder(out, stage)
    tag = read(root / "ready.json")
    require(
        tag["stage"] == stage and tag["source_sha"] == code_head(),
        "wrong source commit",
    )
    require(
        tag["files"] == {f: digest(root / "export" / f) for f in FILES},
        "changed stage files",
    )
    require(
        tag["zip"] == digest(root / ("struct30-" + stage + ".zip")),
        "changed delivery zip",
    )
    return tag


def send(out, stage, refresh=False):
    tag = verify(out, stage)
    root = folder(out, stage)
    path = root / "sync.json"
    if path.exists():
        rec = read(path)
        require(
            rec["verified"]
            and rec["files"] == tag["files"]
            and rec["branch"] == PREFIX + stage,
            "wrong sync tag",
        )
        if not refresh:
            return True
    try:
        sha = publish(root, experiment="struct30-" + stage)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print("SYNC_PENDING", stage, type(exc).__name__, str(exc)[:300])
        return False
    write_json(
        path, dict(sha=sha, files=tag["files"], verified=True, branch=PREFIX + stage)
    )
    return True


def sync(out, refresh=False):
    ok = True
    found = False
    for stage in STAGES:
        if (folder(out, stage) / "ready.json").is_file():
            found = True
            ok = send(out, stage, refresh) and ok
    require(found, "no stage ready to sync")
    return ok
