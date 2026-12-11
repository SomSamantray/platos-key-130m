"""Closed-form linear algebra core for Plato's Key (zero backpropagation)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

ScaleMode = Literal["frobenius", "least_squares", "random_orthogonal", "shuffled"]


@dataclass
class PCABasis:
    """Mean-centered top-r orthonormal principal component basis."""

    mean: torch.Tensor  # [d]
    components: torch.Tensor  # [d, r] orthonormal columns

    @property
    def input_dim(self) -> int:
        return int(self.mean.shape[0])

    @property
    def rank(self) -> int:
        return int(self.components.shape[1])

    @torch.no_grad()
    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project [..., d] activations into [..., r] principal coordinates."""
        mean = self.mean.to(device=x.device, dtype=torch.float32)
        comp = self.components.to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) - mean) @ comp

    @torch.no_grad()
    def reconstruct(self, coords: torch.Tensor) -> torch.Tensor:
        """Map [..., r] principal coordinates back into [..., d] (complement at mean)."""
        mean = self.mean.to(device=coords.device, dtype=torch.float32)
        comp = self.components.to(device=coords.device, dtype=torch.float32)
        return mean + coords.to(torch.float32) @ comp.T


@dataclass
class ProcrustesMap:
    """Closed-form orthogonal Procrustes rotation R and global scale s."""

    mean_a: torch.Tensor  # [d_a]
    mean_b: torch.Tensor  # [d_b]
    rotation: torch.Tensor  # [d_b, d_a] semi-orthogonal (U @ V^T)
    scale: float
    scale_mode: ScaleMode

    @torch.no_grad()
    def transform(self, z_a: torch.Tensor) -> torch.Tensor:
        """Map donor vectors [..., d_a] into recipient space [..., d_b]."""
        x = z_a.to(torch.float32)
        mu_a = self.mean_a.to(device=x.device, dtype=torch.float32)
        mu_b = self.mean_b.to(device=x.device, dtype=torch.float32)
        rot = self.rotation.to(device=x.device, dtype=torch.float32)
        return mu_b + self.scale * ((x - mu_a) @ rot.T)


@torch.no_grad()
def fit_pca(x: torch.Tensor, rank: int) -> PCABasis:
    """Fit top-r principal components in closed form via SVD."""
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"fit_pca expects 2D tensor with >=2 rows, got {tuple(x.shape)}")
    x32 = x.to(dtype=torch.float32, device="cpu")
    mean = x32.mean(dim=0)
    centered = x32 - mean
    eff_rank = min(rank, centered.shape[0] - 1, centered.shape[1])
    if eff_rank < 1:
        eff_rank = min(rank, centered.shape[1])
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:eff_rank].T.contiguous()  # [d, r]
    return PCABasis(mean=mean, components=components)


@torch.no_grad()
def fit_procrustes(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    scale_mode: ScaleMode = "frobenius",
    seed: int = 42,
) -> ProcrustesMap:
    """Fit closed-form Orthogonal Procrustes rotation R and scale s (zero gradient steps)."""
    if z_a.ndim != 2 or z_b.ndim != 2 or z_a.shape[0] != z_b.shape[0]:
        raise ValueError(
            f"fit_procrustes expects matching 2D matrices, got {tuple(z_a.shape)} and {tuple(z_b.shape)}"
        )
    a = z_a.to(dtype=torch.float32, device="cpu")
    b = z_b.to(dtype=torch.float32, device="cpu")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    if scale_mode == "shuffled":
        perm = torch.randperm(b.shape[0], generator=gen)
        b_fit = b[perm]
    else:
        b_fit = b

    mu_a = a.mean(dim=0)
    mu_b = b_fit.mean(dim=0)
    a_c = a - mu_a
    b_c = b_fit - mu_b

    norm_a = torch.linalg.norm(a_c, ord="fro").item()
    norm_b = torch.linalg.norm(b_c, ord="fro").item()
    fro_scale = norm_b / max(norm_a, 1e-8)

    if scale_mode == "random_orthogonal":
        d_b, d_a = b.shape[1], a.shape[1]
        if d_b >= d_a:
            q, _ = torch.linalg.qr(torch.randn(d_b, d_a, generator=gen))
            rotation = q[:, :d_a].contiguous()
        else:
            q, _ = torch.linalg.qr(torch.randn(d_a, d_b, generator=gen))
            rotation = q[:, :d_b].T.contiguous()
        return ProcrustesMap(
            mean_a=mu_a,
            mean_b=mu_b,
            rotation=rotation,
            scale=fro_scale,
            scale_mode=scale_mode,
        )

    # Cross-covariance M = Z_B_centered^T @ Z_A_centered  (shape [d_b, d_a])
    cross_cov = b_c.T @ a_c
    u, _, vh = torch.linalg.svd(cross_cov, full_matrices=False)
    rotation = (u @ vh).contiguous()

    if scale_mode == "least_squares":
        projected = a_c @ rotation.T
        denom = max(float((projected * projected).sum().item()), 1e-8)
        scale = float((b_c * projected).sum().item()) / denom
    else:
        # Both "frobenius" and "shuffled" preserve the target Frobenius spread
        scale = fro_scale

    return ProcrustesMap(
        mean_a=mu_a,
        mean_b=mu_b,
        rotation=rotation,
        scale=scale,
        scale_mode=scale_mode,
    )


@torch.no_grad()
def fit_subspace_procrustes(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    subspace_dim: int = 256,
    scale_mode: ScaleMode = "frobenius",
    seed: int = 42,
) -> tuple[PCABasis, PCABasis, ProcrustesMap]:
    """Fit top-r PCA in both spaces and a closed-form Procrustes map between them."""
    pca_a = fit_pca(z_a, rank=subspace_dim)
    pca_b = fit_pca(z_b, rank=subspace_dim)
    c_a = pca_a.project(z_a)
    c_b = pca_b.project(z_b)
    pmap = fit_procrustes(c_a, c_b, scale_mode=scale_mode, seed=seed)
    return pca_a, pca_b, pmap


@torch.no_grad()
def compute_mknn(z_a: torch.Tensor, z_b: torch.Tensor, k: int = 10) -> float:
    """Compute mutual k-nearest-neighbor similarity (Huh et al., PRH metric)."""
    if z_a.shape[0] != z_b.shape[0]:
        raise ValueError("mKNN requires matched sample counts")
    n = int(z_a.shape[0])
    if n <= 2:
        return 0.0
    k_eff = min(k, n - 1)

    a = z_a.to(dtype=torch.float32, device="cpu")
    b = z_b.to(dtype=torch.float32, device="cpu")
    a = a - a.mean(dim=0, keepdim=True)
    b = b - b.mean(dim=0, keepdim=True)
    a = a / (torch.linalg.norm(a, dim=-1, keepdim=True).clamp_min(1e-8))
    b = b / (torch.linalg.norm(b, dim=-1, keepdim=True).clamp_min(1e-8))

    sim_a = a @ a.T
    sim_b = b @ b.T
    diag = torch.arange(n)
    sim_a[diag, diag] = -1e9
    sim_b[diag, diag] = -1e9

    nn_a = torch.topk(sim_a, k=k_eff, dim=-1).indices  # [n, k]
    nn_b = torch.topk(sim_b, k=k_eff, dim=-1).indices  # [n, k]

    overlap_sum = 0.0
    for i in range(n):
        set_a = set(nn_a[i].tolist())
        set_b = set(nn_b[i].tolist())
        overlap_sum += len(set_a & set_b) / float(k_eff)
    return overlap_sum / float(n)
