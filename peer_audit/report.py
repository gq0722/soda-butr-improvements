"""Report supplementary e5 recall by source geometry, preserving matched image clusters."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from choice.prior import weights
from cross_tile_geometry import DEFAULT_CLASSES
from soda_formal.data import require
from structure30.plan import SEEDS
from .inputs import (
    BASE,
    ELIGIBLE,
    GROUPS,
    EXTRA,
    CONTRASTS,
    stage_info,
    geometry,
    collect_hits,
)
from .geometry import ROOT

LABELS = {
    "repair": "邻片补全",
    "context": "更多上下文",
    "other_peer": "其他邻片",
    "no_peer": "无可读邻片",
    "context16": "边距差 ≥16",
    "context64": "边距差 ≥64",
}
PALETTE = GROUPS + EXTRA


def groups_for_bootstrap(index, groups, draws):
    n = draws.shape[1]
    prepared = {}
    for key in PALETTE:
        ids = sorted(groups[key])
        images = np.array([index[k][0] for k in ids], dtype=int)
        counts = np.bincount(images, minlength=n)
        require(len(counts) == n and len(images) > 0, "empty or broken geometry group")
        present = np.flatnonzero(counts)
        matrix = draws[:, present]
        total = matrix @ counts[present]
        prepared[key] = (ids, images, present, matrix, total)
    return prepared


def delta_table(prepared, left, right, index=None):
    if left is None or right is None:
        return None
    out = {}
    for key, (ids, images, present, matrix, denom) in prepared.items():
        d = np.array([int(k in left) - int(k in right) for k in ids], dtype=np.int64)
        # All objects from a repeated image carry the same bootstrap weight.
        numerator = matrix @ np.bincount(images, weights=d)[present].astype(np.int64)
        eligible = denom > 0
        require(eligible.any(), "no bootstrap support")
        estimates = 100 * numerator[eligible] / denom[eligible]
        both = sum(int(k in left and k in right) for k in ids)
        out[key] = dict(
            n=len(ids),
            images=len(present),
            both=both,
            left_only=int((d == 1).sum()),
            right_only=int((d == -1).sum()),
            neither=len(ids) - both - int((d != 0).sum()),
            net=int(d.sum()),
            delta_recall_pp=float(100 * d.sum() / len(ids)),
            conditional_ci95=np.percentile(estimates, [2.5, 97.5]).tolist(),
            valid=int(eligible.sum()),
        )
        if index is not None and key in GROUPS:
            # Descriptive counts only. Never select the best-performing class.
            labels = np.array([index[k][2] for k in ids])
            support = {}
            for j, name in enumerate(DEFAULT_CLASSES):
                mask = labels == j
                support[name] = dict(
                    n=int(mask.sum()),
                    images=int(len(np.unique(images[mask]))),
                    left_only=int((d[mask] == 1).sum()),
                    right_only=int((d[mask] == -1).sum()),
                    net=int(d[mask].sum()),
                )
            for field in ("n", "net", "left_only", "right_only"):
                require(
                    sum(c[field] for c in support.values()) == out[key][field],
                    "inconsistent class totals",
                )
            out[key]["by_class"] = support
    return out


def compare(prepared, hits, bins, index=None):
    records = []
    for a, b in CONTRASTS:
        if a not in hits or b not in hits:
            continue
        sa, sb = hits[a], hits[b]
        table = delta_table(prepared, sa, sb, index)
        if table:
            all_ids = set.union(*bins.values())
            require(
                sum(table[k]["n"] for k in GROUPS) == len(all_ids),
                "denominator mismatch",
            )
            require(
                sum(table[k]["net"] for k in GROUPS) == len(sa) - len(sb),
                "net mismatch",
            )
            require(
                sum(table[k]["left_only"] for k in GROUPS) == len(sa - sb)
                and sum(table[k]["right_only"] for k in GROUPS) == len(sb - sa),
                "pair changed",
            )
        records.append(dict(left=a, right=b, groups=table))
    return records


def report(root, stage=None):
    stage, files, summary, paired = stage_info(root, stage)
    results = {}
    for split in ("fastdev", "val5017"):
        if split == "val5017" and not paired["validation"]:
            continue
        table = (
            paired["fastdev"] if split == "fastdev" else paired["validation"]["results"]
        )
        gt, index, groups, bins, info = geometry(root, split)
        n = len(gt["images"])
        counts = weights(n)
        require(counts.shape == (1000, n) and counts.max() < 65536, "sampling weights")
        prepared = groups_for_bootstrap(index, groups, counts.astype(np.uint16))
        del counts
        data = {}
        for seed in SEEDS:
            if str(seed) not in table:
                require(stage == "03-pair44" and seed == 45, "missing trained seed")
                continue
            detail = table[str(seed)]["5"]
            hits = collect_hits(root, stage, split, seed, gt, bins, summary, detail)
            data[str(seed)] = dict(
                pairs=compare(prepared, hits, bins, index),
                operating_points={k: detail["arms"][k]["curves"]["20"] for k in hits},
            )
        results[split] = dict(geometry=info, seeds=data)
    return dict(
        training_source=BASE,
        stage=stage,
        source_files=files,
        method="supplementary e5 / NMS A / IoU .50 / <=20 FP per image / thresholds fixed at archived operating points / bootstrap by original image / 1000 draws / 20261223",
        results=results,
    )


def render(data):
    lines = [
        "# 跨切片查询的分层召回核对",
        "",
        f"原训练提交 {data['training_source']}，取完整阶段 {data['stage']} 的第 5 轮。仅报告可核对的比较。",
        "",
        "按原图标注的可见性分组。优先归入补全组，再归入两片完整且最近边距差至少 32 像素的上下文组。剩余两组按邻片能否覆盖可见框中心划分。四组互斥，每个原图目标只数一次。",
        "",
        "固定原图 NMS、IoU 0.5，沿用各模型每图平均误检不超过 20 的工作点。净命中为仅左侧命中数减仅右侧命中数。差值以召回百分点计。区间来自 1,000 次按原图配对重采样，固定归档阈值，未计入阈值估计和训练随机性。该分析为辅助解释，未做多重比较校正。",
    ]
    for split, values in data["results"].items():
        header = "开发集 512 张" if split == "fastdev" else "验证集 5,017 张"
        t = values["geometry"]["total"]
        lines.extend(
            [
                "",
                f"## {header}",
                "",
                f"极小目标 {t['tiny']:,} 个，其中可补全 {t['group_repair']:,} 个，更多上下文 {t['group_context']:,} 个，其他邻片 {t['group_other_peer']:,} 个，无可读邻片 {t['group_no_peer']:,} 个。",
                "",
                "|种子|左减右|组别|目标数|原图数|仅左|仅右|净命中|召回差与条件 95% 区间|",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for seed, record in values["seeds"].items():
            for pair in record["pairs"]:
                prefix = f"|{seed}|{pair['left']} − {pair['right']}|"
                if pair["groups"] is None:
                    lines.append(prefix + "缺少工作点|—|—|—|—|—|—|")
                    continue
                for name in GROUPS:
                    r = pair["groups"][name]
                    a, b = r["conditional_ci95"]
                    lines.append(
                        prefix
                        + f"{LABELS[name]}|{r['n']}|{r['images']}|{r['left_only']}|{r['right_only']}|{r['net']:+d}|{r['delta_recall_pp']:+.2f} [{a:+.2f}, {b:+.2f}]|"
                    )
    lines.extend(
        [
            "",
            "## 解读限制",
            "",
            "各组类别构成不同。在 peer.json 的 by_class 中核对各类样本量、原图数和净命中。不同组的召回变化无法直接解释为因果差异。",
            "",
            "同权重 off 关闭邻片，self 保留几何但改用本片内容。self 只在开发集执行。分组由标注定义，未知真实查询是否对准目标。无可读邻片组也可能因阈值变化、查询偏移或训练变化出现召回差。",
            "",
            "更宽松的 16 像素和更严格的 64 像素条件均排除补全组，作为补充列在 peer.json。它们相互嵌套，不能再加到四组总数中。不能挑其中最好的一项代替预设结果。",
        ]
    )
    return "\n".join(lines) + "\n"


def files_for(data):
    return {
        "PEER.md": render(data).encode("utf8"),
        "peer.json": (
            json.dumps(
                data, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True
            )
            + "\n"
        ).encode("utf8"),
    }


def save(root, target, files):
    require(
        target.is_absolute()
        and not target.is_relative_to(root)
        and not root.is_relative_to(target)
        and not target.is_relative_to(ROOT),
        "provide independent output, outside training OUT and worktree",
    )
    if target.exists():
        require(
            target.is_dir()
            and {p.name for p in target.iterdir()} == set(files)
            and all(
                not (target / name).is_symlink() and (target / name).read_bytes() == raw
                for name, raw in files.items()
            ),
            "existing report differs; use a new export directory",
        )
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "build"
        stage.mkdir()
        for name, raw in files.items():
            (stage / name).write_bytes(raw)
        stage.rename(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=ELIGIBLE)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--push", action="store_true")
    args = p.parse_args()
    source = args.out.resolve()
    data = report(source, args.stage)
    target = args.export.resolve() / data["stage"]
    files = files_for(data)
    save(source, target, files)
    print("PEER_REPORT_READY", data["stage"], target)
    if args.push:
        from .publish import publish

        publish(data["stage"], files)


if __name__ == "__main__":
    main()
