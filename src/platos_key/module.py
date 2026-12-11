"""Embedded Plato's Key module with 256D Procrustes maps, pre-indexed key-bank, and OFF/ON toggle."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from platos_key.compression import get_transformer_layers
from platos_key.math_core import PCABasis, ProcrustesMap

AlignmentMode = Literal[
    "frobenius",
    "least_squares",
    "random_orthogonal",
    "shuffled",
    "mknn_layer",
]


@dataclass
class DonorAlignmentEntry:
    """Compact 256D Procrustes maps and metadata for one donor model family."""

    donor_name: str
    family: str
    donor_layer_idx: int
    recipient_layer_idx: int
    mknn_donor_layer_idx: int
    mknn_recipient_layer_idx: int
    validation_transfer_acc: float
    mknn_peak_score: float
    procrustes_frobenius: ProcrustesMap
    procrustes_least_squares: ProcrustesMap
    procrustes_random: ProcrustesMap
    procrustes_shuffled: ProcrustesMap
    procrustes_mknn: ProcrustesMap | None = None
    recipient_pca_mknn: PCABasis | None = None

    def get_map(self, mode: AlignmentMode) -> ProcrustesMap:
        if mode == "frobenius":
            return self.procrustes_frobenius
        if mode == "least_squares":
            return self.procrustes_least_squares
        if mode == "random_orthogonal":
            return self.procrustes_random
        if mode == "shuffled":
            return self.procrustes_shuffled
        if mode == "mknn_layer":
            if self.procrustes_mknn is None:
                raise ValueError(f"Donor {self.donor_name} has no mKNN-layer map")
            return self.procrustes_mknn
        raise ValueError(f"Unknown alignment mode: {mode}")


@dataclass
class KeyMatch:
    """Result of matching an indexed subject inside a prompt."""

    entity_key: str
    entity_index: int
    subject_end_token_idx: int


def find_subject_last_token_index(
    tokenizer,
    prompt: str,
    subject: str,
    max_length: int | None = None,
) -> int | None:
    """Find the token index corresponding to the last token of `subject` in `prompt`.

    Prefers word-bounded matching so short entity names (e.g., "Tin", "Iron", "Rome")
    cannot match inside unrelated words, falling back to substring match only if needed.
    """
    boundary_pattern = r"(?<!\w)" + re.escape(subject) + r"(?!\w)"
    match = re.search(boundary_pattern, prompt, flags=re.IGNORECASE)
    if match is None:
        match = re.search(re.escape(subject), prompt, flags=re.IGNORECASE)
    if match is None:
        return None
    prefix_through_subject = prompt[: match.end()]
    prefix_ids = tokenizer(prefix_through_subject, add_special_tokens=True)["input_ids"]
    if max_length is not None:
        full_ids = tokenizer(
            prompt, add_special_tokens=True, truncation=True, max_length=max_length
        )["input_ids"]
        if len(prefix_ids) > len(full_ids):
            return None
    else:
        full_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    if not prefix_ids or not full_ids:
        return None
    return min(len(prefix_ids) - 1, len(full_ids) - 1)


class PlatosKeyModule:
    """Self-contained 256D Plato's Key alignment module attached via a forward hook.

    Stores ONLY recipient PCA basis, per-donor orthogonal Procrustes maps, and compact
    FP16 256D donor subject keys (never answer strings or donor model weights).
    """

    def __init__(
        self,
        recipient_pca: PCABasis,
        target_layer_idx: int,
        donors: list[DonorAlignmentEntry],
        entity_names: list[str],
        donor_key_bank: dict[str, torch.Tensor],  # donor_name -> [num_entities, r] fp16
        donor_key_bank_mknn: dict[str, torch.Tensor] | None = None,
        injection_alpha: float = 1.0,
        preserve_orthogonal: bool = False,
    ) -> None:
        self.recipient_pca = recipient_pca
        self.target_layer_idx = target_layer_idx
        self.donors = donors
        self.entity_names = entity_names
        # Longest-first index to prefer specific multi-word entities over substrings
        self._entity_lookup: dict[str, int] = {
            name.strip().lower(): idx for idx, name in enumerate(entity_names)
        }
        self._ordered_entities: list[tuple[str, int]] = sorted(
            [(name, idx) for idx, name in enumerate(entity_names)],
            key=lambda item: len(item[0]),
            reverse=True,
        )
        self.donor_key_bank = {
            k: v.to(dtype=torch.float16, device="cpu").contiguous()
            for k, v in donor_key_bank.items()
        }
        self.donor_key_bank_mknn = {
            k: v.to(dtype=torch.float16, device="cpu").contiguous()
            for k, v in (donor_key_bank_mknn or {}).items()
        }
        self.injection_alpha = float(injection_alpha)
        self.preserve_orthogonal = bool(preserve_orthogonal)

        # Runtime state (zero reload required to toggle)
        self.enabled: bool = True
        self.mode: AlignmentMode = "frobenius"
        self.active_donor_filter: str | None = None  # None = weighted fusion across donors
        # (target_layer, target_tok_idx, aligned_vec, target_pca, expected_seq_len)
        self._active_injection: tuple[int, int, torch.Tensor, PCABasis, int | None] | None = None
        self._injected_prefill: bool = False
        self._hook_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._attached_model: nn.Module | None = None

    def set_enabled(self, enabled: bool) -> None:
        """Toggle Plato's Key injection OFF/ON instantaneously without reloading weights."""
        self.enabled = bool(enabled)

    def set_mode(self, mode: AlignmentMode, donor_filter: str | None = None) -> None:
        """Switch between Frobenius Procrustes and ablation modes without reloading."""
        self.mode = mode
        self.active_donor_filter = donor_filter

    def alignment_tensors(self) -> dict[str, torch.Tensor]:
        """Return all projection & rotation tensors for exact parameter auditing."""
        tensors: dict[str, torch.Tensor] = {
            "recipient_pca.mean": self.recipient_pca.mean,
            "recipient_pca.components": self.recipient_pca.components,
        }
        for d in self.donors:
            tensors[f"donor.{d.donor_name}.rotation"] = d.procrustes_frobenius.rotation
            tensors[f"donor.{d.donor_name}.mean_a"] = d.procrustes_frobenius.mean_a
            tensors[f"donor.{d.donor_name}.mean_b"] = d.procrustes_frobenius.mean_b
        return tensors

    def key_bank_tensor_total(self) -> torch.Tensor:
        """Return concatenated key-bank tensor for exact parameter auditing."""
        if not self.donor_key_bank:
            return torch.empty(0, dtype=torch.float16)
        return torch.cat([t.reshape(-1) for t in self.donor_key_bank.values()], dim=0)

    def match_prompt_entity(
        self,
        tokenizer,
        prompt: str,
        max_length: int | None = None,
    ) -> KeyMatch | None:
        """Locate the first matching pre-indexed entity inside `prompt`."""
        prompt_lower = prompt.lower()
        for entity, idx in self._ordered_entities:
            e_low = entity.lower()
            if e_low not in prompt_lower:
                continue
            pattern = r"(?<!\w)" + re.escape(entity) + r"(?!\w)"
            if re.search(pattern, prompt, flags=re.IGNORECASE):
                tok_idx = find_subject_last_token_index(
                    tokenizer, prompt, entity, max_length=max_length
                )
                if tok_idx is not None:
                    return KeyMatch(
                        entity_key=entity,
                        entity_index=idx,
                        subject_end_token_idx=tok_idx,
                    )
        return None

    @torch.no_grad()
    def compute_aligned_recipient_key(
        self,
        entity_index: int,
        mode: AlignmentMode | None = None,
        donor_filter: str | None = None,
    ) -> tuple[int, torch.Tensor]:
        """Rotate pre-indexed 256D donor subject key(s) into recipient residual space.

        Returns `(layer_idx, aligned_vector [d_recipient])`.
        """
        eff_mode = mode or self.mode
        eff_filter = donor_filter if donor_filter is not None else self.active_donor_filter

        selected = [
            d
            for d in self.donors
            if eff_filter is None or d.donor_name == eff_filter
        ]
        if not selected:
            raise ValueError(f"No donors match filter {eff_filter!r}")

        bank = self.donor_key_bank_mknn if eff_mode == "mknn_layer" else self.donor_key_bank

        weighted_coords: torch.Tensor | None = None
        weight_sum = 0.0
        norms: list[float] = []
        target_layer = (
            selected[0].mknn_recipient_layer_idx
            if eff_mode == "mknn_layer"
            else self.target_layer_idx
        )
        target_pca = (
            selected[0].recipient_pca_mknn
            if (eff_mode == "mknn_layer" and selected[0].recipient_pca_mknn is not None)
            else self.recipient_pca
        )

        # Normalize confidence weights across active donors (minimum 0.1 so every donor contributes)
        for d in selected:
            if d.donor_name not in bank:
                continue
            donor_vec_256 = bank[d.donor_name][entity_index].to(torch.float32)
            pmap = d.get_map(eff_mode)
            mapped_256 = pmap.transform(donor_vec_256)
            norms.append(float(torch.linalg.norm(mapped_256).item()))
            w = max(float(d.validation_transfer_acc), 0.10)
            weighted_coords = mapped_256 * w if weighted_coords is None else weighted_coords + mapped_256 * w
            weight_sum += w

        if weighted_coords is None or weight_sum <= 0:
            raise ValueError(f"Entity index {entity_index} not present in active donor key-bank")

        fused_256 = weighted_coords / weight_sum

        # Preserve Frobenius norm after multi-donor averaging so norm shells stay calibrated
        if len(norms) > 1:
            target_norm = sum(norms) / len(norms)
            cur_norm = float(torch.linalg.norm(fused_256).item())
            if cur_norm > 1e-8:
                fused_256 = fused_256 * (target_norm / cur_norm)

        reconstructed = target_pca.reconstruct(fused_256)
        return target_layer, reconstructed

    def _active_target_pca(self, mode: AlignmentMode | None = None) -> PCABasis:
        eff_mode = mode or self.mode
        if eff_mode == "mknn_layer" and self.donors and self.donors[0].recipient_pca_mknn is not None:
            return self.donors[0].recipient_pca_mknn
        return self.recipient_pca

    def attach(self, model: nn.Module) -> None:
        """Attach forward hooks onto the recipient backbone's causal and mKNN layers."""
        self.detach()
        layers = get_transformer_layers(model)
        hook_layers: set[int] = {self.target_layer_idx}
        for d in self.donors:
            hook_layers.add(d.recipient_layer_idx)
            hook_layers.add(d.mknn_recipient_layer_idx)

        for layer_idx in sorted(hook_layers):
            if 0 <= layer_idx < len(layers):
                handle = layers[layer_idx].register_forward_hook(self._make_hook(layer_idx))
                self._hook_handles.append(handle)
        self._attached_model = model

    def detach(self) -> None:
        """Remove all registered forward hooks."""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        self._attached_model = None

    def _make_hook(self, layer_idx: int):
        def _hook(_module, _inputs, output):
            if not self.enabled or self._active_injection is None or self._injected_prefill:
                return output
            target_layer, target_tok_idx, aligned_vec, target_pca, expected_seq_len = (
                self._active_injection
            )
            if layer_idx != target_layer:
                return output

            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.ndim != 3 or target_tok_idx >= hidden.shape[1]:
                return output
            if expected_seq_len is not None and hidden.shape[1] != expected_seq_len:
                return output

            updated = hidden.clone()
            live_vec = updated[:, target_tok_idx, :].to(torch.float32)
            inj = aligned_vec.to(device=updated.device, dtype=torch.float32).unsqueeze(0)

            if self.preserve_orthogonal:
                comp = target_pca.components.to(device=updated.device, dtype=torch.float32)
                mu = target_pca.mean.to(device=updated.device, dtype=torch.float32)
                live_centered = live_vec - mu
                live_orth = live_centered - (live_centered @ comp) @ comp.T
                inj = inj + live_orth

            blended = (1.0 - self.injection_alpha) * live_vec + self.injection_alpha * inj
            updated[:, target_tok_idx, :] = blended.to(dtype=updated.dtype)
            # One-shot per generation prefill: prevents KV-cached decode steps (seq_len=1) from re-firing
            self._injected_prefill = True

            if isinstance(output, tuple):
                return (updated, *output[1:])
            return updated

        return _hook

    def arm_injection(
        self,
        target_layer: int,
        target_tok_idx: int,
        aligned_vec: torch.Tensor,
        expected_seq_len: int | None = None,
    ) -> None:
        """Arm a one-shot prefill injection explicitly (used by cross-subject swap evaluation)."""
        self._active_injection = (
            target_layer,
            target_tok_idx,
            aligned_vec,
            self._active_target_pca(),
            expected_seq_len,
        )
        self._injected_prefill = False

    def prepare_for_prompt(
        self,
        tokenizer,
        prompt: str,
        subject_override: str | None = None,
        max_length: int | None = None,
    ) -> KeyMatch | None:
        """Arm the forward hook for `prompt` if enabled and an indexed entity matches."""
        self.clear_prompt()
        if not self.enabled:
            return None

        match: KeyMatch | None = None
        if subject_override is not None:
            idx = self._entity_lookup.get(subject_override.strip().lower())
            if idx is not None:
                tok_idx = find_subject_last_token_index(
                    tokenizer, prompt, subject_override, max_length=max_length
                )
                if tok_idx is not None:
                    match = KeyMatch(
                        entity_key=self.entity_names[idx],
                        entity_index=idx,
                        subject_end_token_idx=tok_idx,
                    )
        else:
            match = self.match_prompt_entity(tokenizer, prompt, max_length=max_length)

        if match is None:
            return None

        enc_kwargs = (
            {"truncation": True, "max_length": max_length} if max_length is not None else {}
        )
        expected_len = len(tokenizer(prompt, add_special_tokens=True, **enc_kwargs)["input_ids"])
        target_layer, aligned_vec = self.compute_aligned_recipient_key(match.entity_index)
        self.arm_injection(
            target_layer=target_layer,
            target_tok_idx=match.subject_end_token_idx,
            aligned_vec=aligned_vec,
            expected_seq_len=expected_len,
        )
        return match

    def clear_prompt(self) -> None:
        """Disarm the active prompt injection."""
        self._active_injection = None
        self._injected_prefill = False
