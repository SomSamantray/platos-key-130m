"""Central configuration and immutable budget constants for Plato's Key 130M."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

MAX_TOTAL_PARAMS: int = 130_000_000
MAX_TEMP_DISK_BYTES: int = 5 * 1024 * 1024 * 1024  # 5 GiB
MAX_CALIBRATION_EXAMPLES: int = 5_000
DEFAULT_SUBSPACE_DIM: int = 256
CAUSAL_DEPTH_RANGE: tuple[float, float] = (0.22, 0.38)


@dataclass(frozen=True)
class DonorSpec:
    """Specification for a single open-source donor model processed sequentially."""

    name: str
    model_id: str
    family: str
    max_params_billions: float = 1.5


DEFAULT_BACKBONE_ID: str = "HuggingFaceTB/SmolLM2-135M-Instruct"

DEFAULT_DONORS: tuple[DonorSpec, ...] = (
    DonorSpec(
        name="qwen25_05b",
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        family="qwen2",
        max_params_billions=0.5,
    ),
    DonorSpec(
        name="tinyllama_11b",
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        family="llama",
        max_params_billions=1.1,
    ),
)


@dataclass
class BuildConfig:
    """Configuration for closed-form zero-backprop assembly."""

    backbone_id: str = DEFAULT_BACKBONE_ID
    donors: tuple[DonorSpec, ...] = field(default_factory=lambda: DEFAULT_DONORS)
    subspace_dim: int = DEFAULT_SUBSPACE_DIM
    compression_mode: str = "wanda_ffn"  # "wanda_ffn" (0 layers deleted) or "layer_prune"
    target_backbone_params: int = 128_800_000
    num_layers_to_prune: int = 2
    protect_first_layers: int = 5
    protect_last_layers: int = 5
    causal_depth_min: float = CAUSAL_DEPTH_RANGE[0]
    causal_depth_max: float = CAUSAL_DEPTH_RANGE[1]
    injection_alpha: float = 1.0
    confidence_gate_threshold: float = 0.50  # inject on direct Q&A when backbone top-1 prob < threshold
    graft_alpha: float = 0.08
    graft_rank: int = 64
    mknn_k: int = 10
    max_total_params: int = MAX_TOTAL_PARAMS
    max_temp_disk_bytes: int = MAX_TEMP_DISK_BYTES
    max_calibration_examples: int = MAX_CALIBRATION_EXAMPLES
    output_dir: Path = Path("artifacts/platos-key-130m")
    temp_cache_root: Path = Path(".hf_cache")
    device: str = "auto"
    seed: int = 42

    def validate(self) -> None:
        if self.max_total_params > MAX_TOTAL_PARAMS:
            raise ValueError(
                f"max_total_params ({self.max_total_params}) exceeds hard cap {MAX_TOTAL_PARAMS}"
            )
        if self.max_temp_disk_bytes > MAX_TEMP_DISK_BYTES:
            raise ValueError(
                f"max_temp_disk_bytes ({self.max_temp_disk_bytes}) exceeds hard cap {MAX_TEMP_DISK_BYTES}"
            )
        if self.subspace_dim <= 0 or self.subspace_dim > 512:
            raise ValueError(f"subspace_dim must be in (0, 512], got {self.subspace_dim}")
        if not self.donors:
            raise ValueError("At least one donor model must be configured")
        families = {d.family for d in self.donors}
        if len(self.donors) >= 2 and len(families) < 2:
            raise ValueError("Multi-donor builds must include at least 2 distinct model families")
        for donor in self.donors:
            if donor.max_params_billions > 1.5:
                raise ValueError(
                    f"Donor {donor.name} ({donor.max_params_billions}B) exceeds 1.5B budget"
                )
