"""Optional full forward test on synthetic images. Does not train or load data."""

import torch
from pilot.model import Pilot
from diagnose.readout import FrozenReadout
from .model import ScaleChoice


@torch.no_grad()
def test():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    model = Pilot("Adapt", weights=None).to(device).eval()
    base = model.interact
    base.out.weight.normal_(std=0.05)
    im = torch.rand(2, 3, 800, 800, device=device)
    flags = torch.zeros(2, 4, device=device, dtype=torch.bool)

    def run(block):
        model.interact = block.to(device).eval()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            p = model(im, flags, valid=torch.ones(2, 2, device=device))[0]
        assert all(p[k].isfinite().all() for k in ["pred_boxes", "pred_logits"])
        return [p[k] for k in ["pred_boxes", "pred_logits"]]

    for mode in ["size", "fixed12"]:
        ref = FrozenReadout(base)
        ref.mode = mode
        old = run(ref)
        new = run(ScaleChoice(base, mode))
        for x, y in zip(old, new):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        print(device, mode, "reference parity OK", new[0].shape)
    half = run(ScaleChoice(base, "half"))
    for mode in ["local_gate", "semantic_gate"]:
        arm = ScaleChoice(base, mode)
        new = run(arm)
        for x, y in zip(half, new):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        arm.selector[-1].weight.normal_(std=0.5)
        changed = run(arm)
        assert not torch.equal(half[1], changed[1])
        print(device, mode, "initial half parity OK, active selector changes outputs")


if __name__ == "__main__":
    test()
