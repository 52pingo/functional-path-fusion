"""Minimal smoke test for the V20p fusion module."""

import torch

from v20p import P123FusionLevelV20p, QRGate, count_parameters


def main() -> None:
    torch.manual_seed(0)
    b, c, h, w = 2, 64, 40, 40
    ir = torch.randn(b, c, h, w)
    rgb = torch.randn(b, c, h, w)

    for use_dwt in (True, False):
        block = P123FusionLevelV20p(c, use_dwt=use_dwt).eval()
        with torch.no_grad():
            out = block(ir, rgb)
        print(
            f"P123FusionLevelV20p(ch={c}, use_dwt={use_dwt}): "
            f"output {tuple(out.shape)}, params {count_parameters(block):,}, "
            f"weights {block.get_weights()}"
        )

    gate = QRGate(c).eval()
    with torch.no_grad():
        rgb_eff, q = gate(rgb, ir)
    print(f"QRGate: output {tuple(rgb_eff.shape)}, q mean {q.mean().item():.3f}")


if __name__ == "__main__":
    main()
