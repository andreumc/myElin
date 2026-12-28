#!/usr/bin/env python3
"""Genera fixtures numéricos de referencia en float64 con PyTorch para myElin.

Uso:
    python3 scripts/generate_pytorch_reference.py
    python3 scripts/generate_pytorch_reference.py --output test/fixtures/pytorch_reference.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixtureWriter:
    def __init__(self) -> None:
        self.lines: list[str] = [
            "# myElin PyTorch numerical parity fixture (float64)",
            f"# Generated with PyTorch {torch.__version__}",
        ]
        self.num_scalars = 0
        self.num_matrices = 0

    def add_scalar(self, name: str, value: float) -> None:
        self.lines.append(f"SCALAR {name} {float(value):.17g}")
        self.num_scalars += 1

    def add_matrix(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.detach().cpu().to(torch.float64).contiguous()
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if t.ndim != 2:
            raise ValueError(f"{name}: se esperaba tensor 1D o 2D, recibido {tuple(t.shape)}")
        rows, cols = t.shape
        self.lines.append(f"MATRIX {name} {rows} {cols}")
        flat = t.reshape(-1).tolist()
        self.lines.append(" ".join(f"{v:.17g}" for v in flat))
        self.num_matrices += 1

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def generate_all(writer: FixtureWriter) -> None:
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(2026)

    def randn(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float64) * scale

    # -------------------------------------------------------------------------
    # Caso 1: MLP (4 -> 6 -> 3) + BatchNorm1d + LeakyReLU + SoftmaxCrossEntropy
    # -------------------------------------------------------------------------
    x1 = randn(5, 4, scale=0.9)
    y1 = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.7, 0.2, 0.1],
            [0.1, 0.3, 0.6],
        ],
        dtype=torch.float64,
    )
    w1_myelin = randn(4, 6, scale=0.6)
    bn_w = torch.tensor([1.2, 0.8, 1.5, 0.7, 1.1, 0.9], dtype=torch.float64)
    bn_b = torch.tensor([0.1, -0.2, 0.3, -0.1, 0.05, -0.15], dtype=torch.float64)
    w2_myelin = randn(6, 3, scale=0.5)
    b2_myelin = torch.tensor([[0.15, -0.25, 0.1]], dtype=torch.float64)
    x1_eval = randn(1, 4, scale=0.8)

    l1 = nn.Linear(4, 6, bias=False)
    bn = nn.BatchNorm1d(6, eps=1e-5, momentum=0.2, affine=True, track_running_stats=True)
    l2 = nn.Linear(6, 3, bias=True)
    with torch.no_grad():
        l1.weight.copy_(w1_myelin.T)
        bn.weight.copy_(bn_w)
        bn.bias.copy_(bn_b)
        l2.weight.copy_(w2_myelin.T)
        l2.bias.copy_(b2_myelin.squeeze(0))

    x1_in = x1.clone().detach().requires_grad_(True)
    h1_bn = bn(l1(x1_in))
    assert (h1_bn.abs() > 1e-9).all(), "Entrada demasiado cerca de 0 para LeakyReLU"
    h1 = F.leaky_relu(h1_bn, negative_slope=0.1)
    logits1 = l2(h1)
    loss1 = F.cross_entropy(logits1, y1, reduction="mean")
    loss1_manual = -(y1 * F.log_softmax(logits1, dim=1)).sum() / y1.shape[0]
    assert torch.allclose(loss1, loss1_manual, atol=1e-14, rtol=1e-14)
    loss1.backward()

    bn.eval()
    with torch.no_grad():
        eval_logits1 = l2(F.leaky_relu(bn(l1(x1_eval)), negative_slope=0.1))

    writer.add_matrix("case1_X", x1)
    writer.add_matrix("case1_Y", y1)
    writer.add_matrix("case1_W1", w1_myelin)
    writer.add_matrix("case1_bn_w", bn_w)
    writer.add_matrix("case1_bn_b", bn_b)
    writer.add_matrix("case1_W2", w2_myelin)
    writer.add_matrix("case1_b2", b2_myelin)
    writer.add_matrix("case1_logits", logits1)
    writer.add_scalar("case1_loss", loss1.item())
    writer.add_matrix("case1_grad_X", x1_in.grad)
    writer.add_matrix("case1_grad_W1", l1.weight.grad.T)
    writer.add_matrix("case1_grad_bn_w", bn.weight.grad)
    writer.add_matrix("case1_grad_bn_b", bn.bias.grad)
    writer.add_matrix("case1_grad_W2", l2.weight.grad.T)
    writer.add_matrix("case1_grad_b2", l2.bias.grad)
    writer.add_matrix("case1_bn_running_mean", bn.running_mean)
    writer.add_matrix("case1_bn_running_var", bn.running_var)
    writer.add_matrix("case1_X_eval", x1_eval)
    writer.add_matrix("case1_eval_logits", eval_logits1)

    # -------------------------------------------------------------------------
    # Caso 2: MLP (4 -> 5 -> 1) + LayerNorm + Tanh + BCEWithLogits
    # -------------------------------------------------------------------------
    x2 = randn(4, 4, scale=0.8)
    y2 = torch.tensor([[1.0], [0.0], [1.0], [0.0]], dtype=torch.float64)
    w2_1 = randn(4, 5, scale=0.6)
    b2_1 = randn(1, 5, scale=0.3)
    ln_w = torch.tensor([1.1, 0.9, 1.3, 0.8, 1.2], dtype=torch.float64)
    ln_b = torch.tensor([-0.1, 0.2, -0.05, 0.15, 0.0], dtype=torch.float64)
    w2_2 = randn(5, 1, scale=0.5)
    b2_2 = torch.tensor([[-0.2]], dtype=torch.float64)

    m2_l1 = nn.Linear(4, 5, bias=True)
    m2_ln = nn.LayerNorm(5, eps=1e-5, elementwise_affine=True)
    m2_l2 = nn.Linear(5, 1, bias=True)
    with torch.no_grad():
        m2_l1.weight.copy_(w2_1.T)
        m2_l1.bias.copy_(b2_1.squeeze(0))
        m2_ln.weight.copy_(ln_w)
        m2_ln.bias.copy_(ln_b)
        m2_l2.weight.copy_(w2_2.T)
        m2_l2.bias.copy_(b2_2.squeeze(0))

    x2_in = x2.clone().detach().requires_grad_(True)
    logits2 = m2_l2(torch.tanh(m2_ln(m2_l1(x2_in))))
    loss2 = F.binary_cross_entropy_with_logits(logits2, y2, reduction="mean")
    loss2.backward()

    writer.add_matrix("case2_X", x2)
    writer.add_matrix("case2_Y", y2)
    writer.add_matrix("case2_W1", w2_1)
    writer.add_matrix("case2_b1", b2_1)
    writer.add_matrix("case2_ln_w", ln_w)
    writer.add_matrix("case2_ln_b", ln_b)
    writer.add_matrix("case2_W2", w2_2)
    writer.add_matrix("case2_b2", b2_2)
    writer.add_matrix("case2_logits", logits2)
    writer.add_scalar("case2_loss", loss2.item())
    writer.add_matrix("case2_grad_X", x2_in.grad)
    writer.add_matrix("case2_grad_W1", m2_l1.weight.grad.T)
    writer.add_matrix("case2_grad_b1", m2_l1.bias.grad)
    writer.add_matrix("case2_grad_ln_w", m2_ln.weight.grad)
    writer.add_matrix("case2_grad_ln_b", m2_ln.bias.grad)
    writer.add_matrix("case2_grad_W2", m2_l2.weight.grad.T)
    writer.add_matrix("case2_grad_b2", m2_l2.bias.grad)

    # -------------------------------------------------------------------------
    # Caso 3: Pérdidas de regresión (MSE, MAE, Huber) + Sigmoid / Softmax
    # -------------------------------------------------------------------------
    y3_true = torch.tensor(
        [
            [0.5, -1.2, 2.0],
            [-0.4, 0.8, 1.5],
            [1.1, -0.3, -2.1],
        ],
        dtype=torch.float64,
    )
    y3_pred = torch.tensor(
        [
            [1.6, -1.5, 0.9],
            [-1.3, 1.1, 2.8],
            [0.7, 0.6, -1.9],
        ],
        dtype=torch.float64,
    )
    assert ((y3_pred - y3_true).abs() > 1e-6).all()

    p_mse = y3_pred.clone().detach().requires_grad_(True)
    l_mse = F.mse_loss(p_mse, y3_true, reduction="mean")
    l_mse.backward()

    p_mae = y3_pred.clone().detach().requires_grad_(True)
    l_mae = F.l1_loss(p_mae, y3_true, reduction="mean")
    l_mae.backward()

    p_huber = y3_pred.clone().detach().requires_grad_(True)
    l_huber = F.huber_loss(p_huber, y3_true, reduction="mean", delta=0.75)
    l_huber.backward()

    writer.add_matrix("case3_y_true", y3_true)
    writer.add_matrix("case3_y_pred", y3_pred)
    writer.add_scalar("case3_mse_loss", l_mse.item())
    writer.add_matrix("case3_mse_grad", p_mse.grad)
    writer.add_scalar("case3_mae_loss", l_mae.item())
    writer.add_matrix("case3_mae_grad", p_mae.grad)
    writer.add_scalar("case3_huber_loss", l_huber.item())
    writer.add_matrix("case3_huber_grad", p_huber.grad)
    writer.add_matrix("case3_sigmoid_out", torch.sigmoid(y3_pred))
    writer.add_matrix("case3_softmax_out", F.softmax(y3_pred, dim=1))

    # -------------------------------------------------------------------------
    # Caso 4: Optimizadores (4 pasos) + clip_grad_norm
    # -------------------------------------------------------------------------
    w0 = randn(3, 3, scale=1.0)
    grads = [randn(3, 3, scale=1.2) for _ in range(4)]

    p_clip = w0.clone().detach().requires_grad_(True)
    p_clip.grad = grads[0].clone()
    clip_norm_before = torch.nn.utils.clip_grad_norm_(
        [p_clip], max_norm=1.5, norm_type=2.0
    ).item()

    def run_optim(make_opt) -> torch.Tensor:
        p = w0.clone().detach().requires_grad_(True)
        opt = make_opt([p])
        for g in grads:
            opt.zero_grad()
            p.grad = g.clone()
            opt.step()
        return p.detach()

    w_sgd_nest = run_optim(
        lambda ps: torch.optim.SGD(
            ps, lr=0.1, momentum=0.9, dampening=0.0, weight_decay=0.05, nesterov=True
        )
    )
    w_sgd_damp = run_optim(
        lambda ps: torch.optim.SGD(
            ps, lr=0.1, momentum=0.8, dampening=0.2, weight_decay=0.02, nesterov=False
        )
    )
    w_rmsprop = run_optim(
        lambda ps: torch.optim.RMSprop(
            ps, lr=0.05, alpha=0.9, eps=1e-8, weight_decay=0.03, momentum=0.5, centered=False
        )
    )
    w_rmsprop_c = run_optim(
        lambda ps: torch.optim.RMSprop(
            ps, lr=0.05, alpha=0.9, eps=1e-8, weight_decay=0.0, momentum=0.4, centered=True
        )
    )
    w_adam = run_optim(
        lambda ps: torch.optim.Adam(
            ps, lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1
        )
    )
    w_adamw = run_optim(
        lambda ps: torch.optim.AdamW(
            ps, lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1
        )
    )

    writer.add_matrix("case4_W0", w0)
    for idx, g in enumerate(grads):
        writer.add_matrix(f"case4_G{idx}", g)
    writer.add_scalar("case4_clip_norm_before", clip_norm_before)
    writer.add_matrix("case4_G0_clipped", p_clip.grad)
    writer.add_matrix("case4_W_sgd_nesterov", w_sgd_nest)
    writer.add_matrix("case4_W_sgd_dampening", w_sgd_damp)
    writer.add_matrix("case4_W_rmsprop", w_rmsprop)
    writer.add_matrix("case4_W_rmsprop_centered", w_rmsprop_c)
    writer.add_matrix("case4_W_adam", w_adam)
    writer.add_matrix("case4_W_adamw", w_adamw)

    # -------------------------------------------------------------------------
    # Caso 5: Trayectoria acoplada de 5 pasos (MLP + BN + AdamW + CosineLR + Clip)
    # -------------------------------------------------------------------------
    t_l1 = nn.Linear(4, 6, bias=False)
    t_bn = nn.BatchNorm1d(6, eps=1e-5, momentum=0.2, affine=True, track_running_stats=True)
    t_l2 = nn.Linear(6, 3, bias=True)
    with torch.no_grad():
        t_l1.weight.copy_(w1_myelin.T)
        t_bn.weight.copy_(bn_w)
        t_bn.bias.copy_(bn_b)
        t_l2.weight.copy_(w2_myelin.T)
        t_l2.bias.copy_(b2_myelin.squeeze(0))

    params5 = [t_l1.weight, t_bn.weight, t_bn.bias, t_l2.weight, t_l2.bias]
    opt5 = torch.optim.AdamW(params5, lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    sched5 = torch.optim.lr_scheduler.CosineAnnealingLR(opt5, T_max=5, eta_min=0.005)

    losses5: list[float] = []
    lrs5: list[float] = []
    for _ in range(5):
        lrs5.append(opt5.param_groups[0]["lr"])
        opt5.zero_grad()
        out5 = t_l2(F.leaky_relu(t_bn(t_l1(x1)), negative_slope=0.1))
        loss5 = F.cross_entropy(out5, y1, reduction="mean")
        losses5.append(loss5.item())
        loss5.backward()
        torch.nn.utils.clip_grad_norm_(params5, max_norm=2.0, norm_type=2.0)
        opt5.step()
        sched5.step()

    writer.add_matrix("case5_losses", torch.tensor([losses5], dtype=torch.float64))
    writer.add_matrix("case5_lrs", torch.tensor([lrs5], dtype=torch.float64))
    writer.add_matrix("case5_W1_final", t_l1.weight.T)
    writer.add_matrix("case5_W2_final", t_l2.weight.T)
    writer.add_matrix("case5_b2_final", t_l2.bias)
    writer.add_matrix("case5_bn_running_mean", t_bn.running_mean)
    writer.add_matrix("case5_bn_running_var", t_bn.running_var)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_out = repo_root / "test" / "fixtures" / "pytorch_reference.txt"

    parser = argparse.ArgumentParser(description="Genera fixtures PyTorch float64 para myElin.")
    parser.add_argument("--output", type=Path, default=default_out, help="Ruta del fichero de salida.")
    args = parser.parse_args()

    writer = FixtureWriter()
    generate_all(writer)
    writer.write(args.output)
    print(
        f"Fixture PyTorch ({torch.__version__}) generado en {args.output} "
        f"[{writer.num_scalars} escalares, {writer.num_matrices} matrices]."
    )


if __name__ == "__main__":
    main()
