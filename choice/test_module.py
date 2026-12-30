"""Run from the diagnostic worktree with its root on PYTHONPATH."""

import torch
from copy import deepcopy
from pilot.scale import Interaction
from diagnose.readout import FrozenReadout
from .model import ScaleChoice


def parity(device, amp):
    torch.manual_seed(42)

    def rand(*s):
        return torch.randn(*s, device=device)

    a, b, c, d = [rand(2, 256, w, w) for w in (32, 16, 8, 4)]
    feats = [a, b, c, d]
    p = rand(2, 1, 32, 32)
    p[:, :, :2, :2] = 0  # tie
    p[:, :, 2:4, 2:4] = -1000
    f = dict(
        obj=p.requires_grad_(),
        fused=rand(2, 2, 32, 32).requires_grad_(),
        local=rand(2, 2, 32, 32),
        u=torch.ones_like(p),
        z=rand(2, 16, 32, 32).requires_grad_(),
        regional=[rand(2, 6, k, k) for k in (1, 2, 4)],
        extent=torch.tensor([[1.0, 1.0], [0.88, 0.73]], device=device)[:, None, None, :],
    )
    base = Interaction("adaptive").to(device)
    # Open the normally zero-initialized projection to exercise a nontrivial route.
    with torch.no_grad():
        base.out.weight.normal_(std=0.08)
    x = ScaleChoice(deepcopy(base), "local_gate").to(device)
    y = ScaleChoice(deepcopy(base), "semantic_gate").to(device)
    y.load_state_dict(x.state_dict())
    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        with torch.no_grad():
            for mode in ("fixed12", "size"):
                ref = FrozenReadout(deepcopy(base)).eval()
                ref.mode = mode
                v = ref(list(feats), f, 128)[0]
                alt = ScaleChoice(deepcopy(base), mode)
                w = alt(list(feats), f, 128)[0]
                assert torch.equal(v, w) and not torch.equal(w, a), mode
            half = ScaleChoice(deepcopy(base), "half")(list(feats), f, 128)[0]
            assert torch.equal(half, x(list(feats), f, 128)[0])
            assert torch.equal(half, y(list(feats), f, 128)[0])
            assert torch.equal(
                ScaleChoice(Interaction("adaptive").to(device), "semantic_gate").to(device)(
                    list(feats), f, 128
                )[0],
                a,
            )
        out = y(list(feats), f, 128)[0]
    (out - a).square().mean().backward()
    assert f["fused"].grad is None and f["obj"].grad is None
    assert y.selector[-1].weight.grad.abs().sum() > 0
    assert f["z"].grad.isfinite().all() and f["z"].grad.abs().sum() > 0
    with torch.no_grad():
        y.selector[-1].weight.normal_(std=0.3)
        x.load_state_dict(y.state_dict())
    alpha = y.read(feats, f)[-1]
    assert not torch.equal(x.read(feats, f)[-1], alpha)
    alpha.mean().backward()
    assert y.context.weight.grad.abs().sum() > 0
    print(
        "PASS",
        device,
        amp,
        "additional parameters",
        sum(i.numel() for i in y.parameters()) - sum(i.numel() for i in base.parameters()),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    parity("cpu", False)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        parity("cuda", True)
