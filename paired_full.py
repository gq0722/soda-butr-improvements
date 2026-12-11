"""Full-data factorial experiment using paired detections from overlapping tiles."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.ops import box_iou


SETTINGS = json.loads((Path(__file__).resolve().parent / "configs" / "paired_full.json").read_text())
GROUPS = ("A", "L", "Q", "LQ")
SWEEP_GROUPS = ("A", "M", "V", "V2", "V4", "S", "P")


def prepare_pairs(groups, coords):
    """Choose mutual class-compatible neighbours, preferring the best overlap globally."""
    candidates = []
    offsets = []
    total = 0
    for rows in groups:
        offsets.append(total)
        total += len(rows)
    for i, (x, y) in enumerate(coords):
        for j, (u, v) in enumerate(coords[:i]):
            if abs(x-u) >= 800 or abs(y-v) >= 800:
                continue
            common = [max(x,u), max(y,v), min(x,u)+800, min(y,v)+800]
            indices = []
            for rows in (groups[i], groups[j]):
                center = (rows[:, :2]+rows[:, 2:4])/2
                valid = (center >= center.new_tensor(common[:2])).all(1)
                valid &= (center <= center.new_tensor(common[2:])).all(1)
                indices.append(torch.where(valid & (rows[:, 4] >= SETTINGS["min_score"]))[0])
            a, b = indices
            if not len(a) or not len(b):
                continue
            p, q = groups[i][a], groups[j][b]
            overlap = box_iou(p[:, :4], q[:, :4]).nan_to_num()
            overlap.masked_fill_(p[:, 5, None] != q[None, :, 5], 0)
            quality, near = overlap.max(1)
            mutual = overlap.argmax(0)[near] == torch.arange(len(a))
            for k in torch.where(mutual & (quality >= SETTINGS["min_pair_iou"]))[0].tolist():
                candidates.append((float(quality[k]), i, int(a[k]), j, int(b[near[k]])))
    used = set()
    pairs = []
    for _, i, a, j, b in sorted(candidates, reverse=True):
        left, right = offsets[i]+a, offsets[j]+b
        if left in used or right in used:
            continue
        used.update([left, right])
        if groups[j][b,4] > groups[i][a,4]:
            left, right = right, left
            i, j = j, i
        pairs.append((left, right, *coords[i], *coords[j]))
    return torch.tensor(pairs,dtype=torch.long).reshape(-1,6)


def size(box):
    return (box[:, 2:]-box[:, :2]).clamp_min(1).repeat(1,2)


def margins(box, origin):
    return torch.cat((box[:,:2]-origin, origin+800-box[:,2:]),1)/size(box)


def quality_target(box, labels, gt, gt_labels):
    if len(gt) == 0:
        return torch.zeros(len(box)), torch.zeros(len(box),dtype=torch.long)
    overlaps = box_iou(box,gt).nan_to_num()
    overlaps.masked_fill_(labels[:,None] != gt_labels[None,:],0)
    return overlaps.max(1)


class PairHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.edges = nn.Sequential(nn.Linear(14,SETTINGS["hidden_dim"]),nn.ReLU(),nn.Linear(SETTINGS["hidden_dim"],4))
        self.confidence = nn.Sequential(nn.Linear(18,SETTINGS["hidden_dim"]),nn.ReLU(),nn.Linear(SETTINGS["hidden_dim"],1))
        for head in (self.edges,self.confidence):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, rows, pairs):
        p, q = rows[pairs[:,0]], rows[pairs[:,1]]
        box = p[:,:4]
        delta = ((q[:,:4]-box)/size(box)).clamp(-1,1)
        features = torch.cat((delta, margins(box,pairs[:,2:4]).clamp(0,2),
                              margins(q[:,:4],pairs[:,4:6]).clamp(0,2),p[:,4:5],q[:,4:5]),1)
        moved = box + self.edges(features).tanh()*SETTINGS["edge_delta_scale"]*delta*size(box)
        valid = (moved[:,2:] > moved[:,:2]).all(1,keepdim=True)
        moved = torch.where(valid,moved,box)
        def score(b):
            change = (b-box)/size(box)
            shift = self.confidence(torch.cat((features, change.detach()),1)).flatten().tanh()
            return torch.sigmoid(torch.logit(p[:,4].clamp(1e-6,1-1e-6))+shift)
        return box,moved,score(box),score(moved)


def cross_tile_edges(rows, pairs, width, height):
    """Return each prediction with its distances and internal boundary mask."""
    for view in range(2):
        box = rows[pairs[:, view], :4]
        origin = pairs[:, 2 + 2*view:4 + 2*view]
        end = origin + 800
        internal = torch.cat((origin > 0, end < end.new_tensor([width, height])), 1)
        distance = torch.cat((box[:, :2] - origin, end - box[:, 2:]), 1)
        yield box, distance, internal


def geometry_controls(rows, pairs, width, height, sweep=False):
    (first, d1, internal1), (second, d2, internal2) = cross_tile_edges(rows, pairs, width, height)
    mean = (first + second) / 2

    def hard_rule(tolerance, fallback):
        near_first = internal1 & (d1 <= tolerance)
        near_second = internal2 & (d2 <= tolerance)
        moved = torch.where(near_first & ~near_second, second, fallback)
        moved = torch.where(near_second & ~near_first, first, moved)
        valid = (moved[:, 2:] > moved[:, :2]).all(1, keepdim=True)
        return torch.where(valid, moved, fallback)

    boxes = {"A": first, "M": mean, "V": hard_rule(1, mean)}
    if sweep:
        relative_margin = size(mean) / 2
        w1 = torch.where(internal1, (d1 / relative_margin).clamp(0, 1), 1)
        w2 = torch.where(internal2, (d2 / relative_margin).clamp(0, 1), 1)
        total = w1 + w2
        soft = torch.where(total > 0, (w1*first + w2*second) / total.clamp_min(1e-6), mean)
        valid = (soft[:, 2:] > soft[:, :2]).all(1, keepdim=True)
        boxes.update(V2=hard_rule(2, mean), V4=hard_rule(4, mean),
                     S=torch.where(valid, soft, mean), P=hard_rule(1, first))
    return boxes


def geometry_diagnostics(rows, pairs, boxes, gt, labels, width, height, edge_details=False):
    """Post-prediction diagnostic. Attribute both views to the same annotated object."""
    small = ((gt[:, 2:] - gt[:, :2]).prod(1) <= 144)
    result = {"es_gt": int(small.sum()), "paired_es_gt": 0, "strata": {}}
    if edge_details:
        result["paired_clipped_es_gt"] = 0
        result["clipped_edges"] = {"counts": [0]*4, "sum_error_px": {}}
    if not len(gt) or not len(pairs):
        return result
    first, second = rows[pairs[:, 0]], rows[pairs[:, 1]]
    q1, id1 = quality_target(first[:, :4], first[:, 5], gt, labels)
    q2, id2 = quality_target(second[:, :4], second[:, 5], gt, labels)
    matched = (q1 >= 0.5) & (q2 >= 0.5) & (id1 == id2)
    result["paired_es_gt"] = len(id1[matched & small[id1]].unique())
    target = gt[id1]
    clipped_edges = torch.zeros_like(target, dtype=torch.bool)
    for origin in (pairs[:, 2:4], pairs[:, 4:6]):
        end = origin + 800
        clipped_edges[:, :2] |= (target[:, :2] < origin) & (origin > 0)
        clipped_edges[:, 2:] |= (target[:, 2:] > end) & (end < end.new_tensor([width, height]))
    clipped = clipped_edges.any(1)
    if edge_details:
        result["paired_clipped_es_gt"] = len(id1[matched & clipped & small[id1]].unique())
        edge_mask = clipped_edges & matched[:, None]
        result["clipped_edges"] = {
            "counts": edge_mask.sum(0).tolist(),
            "sum_error_px": {
                group: (box - target).abs().masked_fill(~edge_mask, 0).sum(0).tolist()
                for group, box in boxes.items()
            },
        }
    for name, mask in (("clipped", matched & clipped), ("visible", matched & ~clipped)):
        truth = target[mask]
        stats = {"pairs": len(truth)}
        for group, candidate in boxes.items():
            box = candidate[mask]
            inter = (torch.minimum(box[:, 2:], truth[:, 2:]) -
                     torch.maximum(box[:, :2], truth[:, :2])).clamp_min(0).prod(1)
            union = (box[:, 2:] - box[:, :2]).prod(1) + (truth[:, 2:] - truth[:, :2]).prod(1) - inter
            stats[group] = {"sum_iou": float((inter / union.clamp_min(1e-9)).sum()),
                            "sum_absolute_edge_error_px": (box - truth).abs().sum(0).tolist()}
        result["strata"][name] = stats
    return result


def update(head, optimizer, rows, pairs, gt, labels):
    if not len(pairs):
        return 0
    base, moved, raw_score, moved_score = head(rows,pairs)
    cls=rows[pairs[:,0],5]
    q, idx = quality_target(base,cls,gt,labels)
    positive = q >= SETTINGS["train_positive_iou"]
    # Negatives also supervise score calibration; localization uses attributable GT only.
    loc = moved.sum()*0
    if positive.any():
        residual=(moved[positive]-gt[idx[positive]])/size(base[positive])
        loc=nn.functional.smooth_l1_loss(residual,torch.zeros_like(residual),beta=SETTINGS["smooth_l1_beta"])
    new_q,_=quality_target(moved.detach(),cls,gt,labels)
    thresholds=torch.arange(.50,.96,.05)
    def bce(score, iou):
        target=(iou[:,None]>=thresholds).float().mean(1)
        return nn.functional.binary_cross_entropy(score,target)
    loss=loc+(bce(raw_score,q)+bce(moved_score,new_q))/2
    if not torch.isfinite(loss):
        raise ValueError("Non-finite pair loss")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return len(pairs)


def save(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def run(args,train,val,work,read,axis,detect,merge,measure,classes):
    sweep = getattr(args, "geometry_sweep", False)
    manifest=dict(seed=args.seed,checkpoint=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                  train=len(train),val=len(val),version=1, settings=SETTINGS)
    reference = args.geometry_reference
    groups_to_score = ("A", "M", "V", "L") if reference else GROUPS
    if sweep:
        groups_to_score = SWEEP_GROUPS
        manifest.update(geometry_sweep_version=1, geometry_groups=list(groups_to_score))
    if reference:
        if reference.resolve() == work.resolve():
            raise ValueError("Choose a separate geometry output directory")
        if json.loads((reference/"paired_config.json").read_text()) != manifest:
            raise ValueError("Reference checkpoint, settings, split sizes or seed differ")
        head_file = reference/"pair_heads.pt"
        manifest["geometry_version"] = 1
        manifest["head_sha256"] = hashlib.sha256(head_file.read_bytes()).hexdigest()
    runfile=work/"paired_config.json"
    if runfile.exists() and json.loads(runfile.read_text())!=manifest:
        raise RuntimeError("Resume config differs; choose another output directory")
    runfile.write_text(json.dumps(manifest,indent=2))
    ckpt=work/"pair_heads.pt"
    offset=seen=0
    head = PairHeads() if not sweep else None
    if not sweep and not reference:
        opt = torch.optim.AdamW(head.parameters(), lr=SETTINGS["learning_rate"])
    if reference:
        ck = torch.load(head_file, map_location="cpu", weights_only=True)
        head.load_state_dict(ck["head"])
        offset, seen = ck["offset"], ck["pairs"]
        if offset != len(train):
            raise ValueError("Reference head training is incomplete")
    elif not sweep and ckpt.exists():
        ck=torch.load(ckpt,weights_only=True)
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["optimizer"])
        offset,seen=ck["offset"],ck["pairs"]

    def forward_image(im):
        coords=[(x,y) for y in axis(im.height) for x in axis(im.width)]
        with torch.no_grad():
            groups=[detect(im,xy) for xy in coords]
        return torch.cat(groups), prepare_pairs(groups,coords)

    for i in range(offset, 0 if sweep else len(train)):
        im,gt,labels=read("train",train[i])
        rows,pairs=forward_image(im)
        seen+=update(head,opt,rows,pairs,gt,labels)
        if (i+1)%SETTINGS["checkpoint_interval_images"]==0 or i+1==len(train):
            save(dict(head=head.state_dict(),optimizer=opt.state_dict(),offset=i+1,pairs=seen),ckpt)
            print("train originals",i+1,len(train),"paired examples",seen,flush=True)
    if not sweep and seen==0:
        raise ValueError("No matched training detections")
    if head is not None:
        head.eval()
    pred=work/"predictions"
    pred.mkdir(exist_ok=True)
    gtdata=dict(info={},images=[],annotations=[],categories=[dict(id=i+1,name=c) for i,c in enumerate(classes)])
    with torch.no_grad():
        for i,name in enumerate(val):
            im,gt,labels=read("val",name)
            gtdata["images"].append(dict(id=int(name),width=im.width,height=im.height))
            for (l,t,r,b),c in zip(gt.tolist(),labels.tolist()):
                gtdata["annotations"].append(dict(id=len(gtdata["annotations"])+1,image_id=int(name),
                    category_id=c+1,bbox=[l,t,r-l,b-t],area=(r-l)*(b-t),iscrowd=0))
            path=pred/(name+".json")
            if path.exists():
                continue
            rows,pairs=forward_image(im)
            record=dict(image=name,pairs=len(pairs))
            boxes = {}
            if len(pairs):
                if reference or sweep:
                    boxes = geometry_controls(rows, pairs, im.width, im.height, sweep=sweep)
                if head is not None:
                    _, moved, score0, score1 = head(rows, pairs)
                    moved[:, 0::2].clamp_(0, im.width)
                    moved[:, 1::2].clamp_(0, im.height)
                    boxes.update(L=moved, LQ=moved)
            for group in groups_to_score:
                det = rows.clone()
                if len(pairs):
                    ids = pairs[:, 0]
                    if group in boxes and group != "A":
                        det[ids, :4] = boxes[group]
                    if "Q" in group:
                        det[ids, 4] = score1 if group == "LQ" else score0
                kept=merge([det])
                result=[]
                for c in range(len(classes)):
                    subset=kept[kept[:,5]==c][:100]
                    for l,t,r,b,s,_ in subset.tolist():
                        result.append(dict(image_id=int(name),category_id=c+1,bbox=[l,t,r-l,b-t],score=s))
                record[group]=result
            if reference or sweep:
                evaluated = {group: boxes[group] for group in groups_to_score if group in boxes}
                record["diagnostics"] = geometry_diagnostics(
                    rows, pairs, evaluated, gt, labels, im.width, im.height, edge_details=sweep
                )
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record,separators=(",",":")))
            tmp.replace(path)
            if (i+1)%32==0:
                print("validation originals",i+1,len(val),flush=True)
    assert len(list(pred.glob("*.json")))==len(val)
    scores={g:measure(gtdata,g) for g in groups_to_score}
    interaction={} if reference or sweep else {m:scores["LQ"][m]-scores["L"][m]-scores["Q"][m]+scores["A"][m]
                 for m in ("AP","AP50","AP75","APeS") if all(scores[g].get(m) is not None for g in GROUPS)}
    report=dict(**manifest,paired_training_examples=seen,classes=classes,groups=scores,
                interaction_points=interaction,protocol="converted SODA-D validation; no official ignore regions")
    if reference:
        previous = json.loads((reference/"metrics.json").read_text())["groups"]
        for group in ("A", "L"):
            for metric in ("AP", "AP50", "AP75", "APeS"):
                if abs(scores[group][metric] - previous[group][metric]) > 0.01:
                    raise ValueError(f"{group} {metric} differs from reference by over 0.01 points")
    (work/"metrics.json").write_text(json.dumps(report,indent=2))
    print("Complete:",work/"metrics.json",flush=True)

