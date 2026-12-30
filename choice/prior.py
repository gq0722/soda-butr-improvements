"""CPU-only paired comparison. Reuse saved draws, or replay the original A predictions."""

import numpy as np

from aligned30.paired import ground_truth
from diagnose.stats import bootstrap
from .protocol import HERE, DRAWS, read, require, digest


def weights(n):
    return np.random.default_rng(20261223).multinomial(n, np.full(n, 1 / n), DRAWS)


def contrast(a, b, samples, metrics):
    result = dict(left=a, right=b)
    for j, name in enumerate(("AP", "APeS")):
        x, y = samples[a][j], samples[b][j]
        mask = np.isfinite(x)
        require(
            np.array_equal(mask, np.isfinite(y)) and mask.sum() == (1000, 966)[j],
            "unexpected valid draws for " + name,
        )
        delta = x[mask] - y[mask]
        result[name] = dict(
            delta=metrics[a][name] - metrics[b][name],
            ci95=np.percentile(delta, [2.5, 97.5]).tolist(),
            valid=len(delta),
        )
    return result


def compare(out):
    ref = read(HERE / "prior.json")
    samples, scores = {}, {}
    for arm, expected in ref["modes"].items():
        file = out / arm / "statistics.json"
        scores[arm] = expected["metrics"]
        if file.is_file():
            cached = read(file)
            require(
                cached["key"] == dict(run=ref["run"], mode=arm, sha=expected["sha"]),
                "wrong cache provenance " + arm,
            )
            samples[arm] = np.array(cached["draws"], dtype=float)
        else:
            pred = out / arm / "predictions_A.json"
            require(
                pred.is_file() and digest(pred) == expected["sha"], "missing cache or predictions " + arm
            )
            print("REBUILD CPU", arm, flush=True)
            samples[arm], _ = bootstrap(ground_truth(), read(pred), scores[arm], weights(512))
        require(samples[arm].shape == (2, DRAWS), "unexpected draw shape")
    for old in ref["pairs"]:
        new = contrast(old["left"], old["right"], samples, scores)
        for k in ("AP", "APeS"):
            for field in ("ci95", "delta", "valid"):
                require(
                    np.allclose(new[k][field], old[k][field], atol=1e-9, rtol=0),
                    "existing paired interval does not reproduce",
                )
    return dict(
        contrast("size", "fixed12", samples, scores),
        rule="A",
        exploratory=True,
        source=ref["source"],
        draws=DRAWS,
        old_contrasts_verified=2,
    )
