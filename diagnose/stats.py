"""Image-level paired intervals, and recall under a common false-positive budget."""
import numpy as np

from aligned30.paired import COCO, COCOeval, events, ap
from soda_formal.data import require


BUDGETS = (10, 20, 25)
CONTRASTS = (('size', 'legacy'), ('anchor', 'size'), ('anchor', 'legacy'),
             ('legacy', 'fixed12'), ('local', 'legacy'), ('mix10', 'legacy'))


def operating_points(scores, fp, tp, tiny, total, total_tiny, n, budgets=BUDGETS):
    """Choose the last complete score group not exceeding each budget, preserving ties."""
    require(total > 0 and total_tiny > 0 and n > 0, 'empty validation support')
    order = np.argsort(-scores, kind='mergesort')
    scores = scores[order]
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True]) if len(scores) else []
    tp, fp, tiny = [np.r_[0, np.cumsum(x[order])[ends]] for x in (tp, fp, tiny)]
    points = {}
    for limit in budgets:
        key = str(limit)
        if fp[-1] < limit*n:
            points[key] = None  # Cannot reach it above the archived score floor.
            continue
        idx = np.searchsorted(fp, limit*n, side='right')-1
        points[key] = dict(threshold=float(scores[ends[idx-1]]) if idx else None,
                           fp_per_image=float(fp[idx]/n), recall=float(tp[idx]*100/total),
                           tiny_recall=float(tiny[idx]*100/total_tiny))
    return points


def recall_curve(gt, det):
    ref = COCO()
    ref.dataset = gt
    ref.createIndex()
    if det:
        pred = ref.loadRes(det)
    else:
        pred = COCO()
        pred.dataset = dict(gt, annotations=[])
        pred.createIndex()
    ev = COCOeval(ref, pred, 'bbox')
    ev.params.iouThrs = np.array([.5])
    ev.params.areaRng = [[0, 1e10], [0, 144]]
    ev.params.areaRngLbl = ['all', 'extremely_small']
    ev.params.maxDets = [100]
    ev.evaluate()
    rows = np.asarray(ev.evalImgs, dtype=object).reshape(-1, 2, len(gt['images']))
    blocks = []
    support = [0, 0]
    for a in (0, 1):
        for row in rows[:, a, :].flat:
            if row is None:
                continue
            support[a] += int(np.sum(np.asarray(row['gtIgnore']) == 0))
            score = np.asarray(row['dtScores'])
            valid = ~row['dtIgnore'][0].astype(bool)
            hit = (row['dtMatches'][0] > 0)
            # Only false positives from the all-area evaluation count against the budget.
            blocks.append(np.stack((score, valid & ~hit & (a == 0), valid & hit & (a == 0),
                                    valid & hit & (a == 1)), 1))
    combined = np.concatenate(blocks)
    return operating_points(*combined.T, *support, len(gt['images']))


def bootstrap(gt, det, metrics, weights):
    diagnostic = {}
    tables = events(gt, det, diagnostic)
    ones = np.ones(len(gt['images']), dtype=np.int64)
    draws = []
    for key, cats in zip(('AP', 'APeS'), tables):
        require(abs(ap(cats, ones)-metrics[key]) < .001, f'COCO replay mismatch {key}')
        draws.append(np.array([ap(cats, w) for w in weights]))
    return np.stack(draws), diagnostic


def differences(samples, metrics):
    results = []
    for left, right in CONTRASTS:
        result = dict(left=left, right=right)
        for k, name in enumerate(('AP', 'APeS')):
            diff = samples[left][k] - samples[right][k]
            valid = diff[np.isfinite(diff)]
            require(len(valid) >= .95*len(diff), 'too many missing categories')
            result[name] = dict(delta=metrics[left][name]-metrics[right][name],
                                ci95=np.percentile(valid, [2.5, 97.5]).tolist(), valid=len(valid))
        results.append(result)
    return results
