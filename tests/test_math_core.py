"""Unit tests for closed-form math core and zero-backprop source invariant."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

from platos_key.math_core import (
    compute_mknn,
    fit_pca,
    fit_procrustes,
    fit_subspace_procrustes,
)


def test_procrustes_exact_orthogonal_recovery():
    gen = torch.Generator().manual_seed(7)
    n, d = 120, 32
    z_a = torch.randn(n, d, generator=gen) * 1.5 + 0.4
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
    true_scale = 2.35
    shift_b = torch.randn(d, generator=gen)
    z_b = shift_b + true_scale * ((z_a - z_a.mean(dim=0)) @ q.T)

    pmap = fit_procrustes(z_a, z_b, scale_mode="frobenius")
    pred = pmap.transform(z_a)
    max_err = float((pred - z_b).abs().max().item())
    assert max_err < 1e-4
    assert abs(pmap.scale - true_scale) < 1e-4


def test_frobenius_preserves_target_spread_while_ls_shrinks_under_noise():
    gen = torch.Generator().manual_seed(11)
    n, d = 200, 24
    z_a = torch.randn(n, d, generator=gen)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
    noise = torch.randn(n, d, generator=gen) * 1.2
    z_b = (z_a @ q.T) + noise

    pmap_frob = fit_procrustes(z_a, z_b, scale_mode="frobenius")
    pmap_ls = fit_procrustes(z_a, z_b, scale_mode="least_squares")

    # Least-squares underestimates spread when noise is present (Plato's Key Sec. 1)
    assert pmap_ls.scale < pmap_frob.scale

    pred_frob = pmap_frob.transform(z_a)
    norm_target = torch.linalg.norm(z_b - z_b.mean(dim=0), ord="fro").item()
    norm_frob = torch.linalg.norm(pred_frob - pred_frob.mean(dim=0), ord="fro").item()
    assert abs(norm_frob - norm_target) / norm_target < 1e-4


def test_subspace_procrustes_handles_different_widths():
    gen = torch.Generator().manual_seed(19)
    n = 100
    latent = torch.randn(n, 16, generator=gen)
    proj_a, _ = torch.linalg.qr(torch.randn(64, 16, generator=gen))
    proj_b, _ = torch.linalg.qr(torch.randn(40, 16, generator=gen))
    z_a = latent @ proj_a.T + 0.3
    z_b = 1.8 * (latent @ proj_b.T) - 0.5

    pca_a, pca_b, pmap = fit_subspace_procrustes(z_a, z_b, subspace_dim=16, scale_mode="frobenius")
    recon = pca_b.reconstruct(pmap.transform(pca_a.project(z_a)))
    cos = torch.nn.functional.cosine_similarity(recon, z_b, dim=-1).mean().item()
    assert cos > 0.999


def test_random_and_shuffled_controls_break_alignment():
    gen = torch.Generator().manual_seed(23)
    z_a = torch.randn(100, 16, generator=gen)
    q, _ = torch.linalg.qr(torch.randn(16, 16, generator=gen))
    z_b = z_a @ q.T

    p_true = fit_procrustes(z_a, z_b, scale_mode="frobenius", seed=42)
    p_rand = fit_procrustes(z_a, z_b, scale_mode="random_orthogonal", seed=42)
    p_shuf = fit_procrustes(z_a, z_b, scale_mode="shuffled", seed=42)

    cos_true = torch.nn.functional.cosine_similarity(p_true.transform(z_a), z_b, dim=-1).mean().item()
    cos_rand = torch.nn.functional.cosine_similarity(p_rand.transform(z_a), z_b, dim=-1).mean().item()
    cos_shuf = torch.nn.functional.cosine_similarity(p_shuf.transform(z_a), z_b, dim=-1).mean().item()

    assert cos_true > 0.999
    assert cos_rand < 0.4
    assert cos_shuf < 0.4


def test_mknn_identical_vs_shuffled():
    gen = torch.Generator().manual_seed(31)
    z_a = torch.randn(80, 20, generator=gen)
    q, _ = torch.linalg.qr(torch.randn(20, 20, generator=gen))
    z_b_rot = 2.0 * (z_a @ q.T) + 0.7
    z_b_shuf = z_b_rot[torch.randperm(80, generator=gen)]

    assert compute_mknn(z_a, z_b_rot, k=10) > 0.99
    assert compute_mknn(z_a, z_b_shuf, k=10) < 0.30


def test_pca_rank_clamping():
    x = torch.randn(10, 32)
    basis = fit_pca(x, rank=256)
    assert basis.rank == 9
    coords = basis.project(x)
    assert coords.shape == (10, 9)


def test_zero_backprop_ast_invariant():
    """R3 hard invariant: zero .backward() or torch.optim calls in src/ or scripts/."""
    repo_root = Path(__file__).resolve().parents[1]
    forbidden_attrs = {"backward", "step", "zero_grad"}
    for folder in (repo_root / "src", repo_root / "scripts"):
        for py_file in folder.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and "torch.optim" in node.module:
                    raise AssertionError(f"Forbidden torch.optim import in {py_file}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "torch.optim" in alias.name:
                            raise AssertionError(f"Forbidden torch.optim import in {py_file}")
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in forbidden_attrs
                ):
                    raise AssertionError(
                        f"Forbidden gradient call '.{node.func.attr}()' in {py_file}:{node.lineno}"
                    )
