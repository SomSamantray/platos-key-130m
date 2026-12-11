"""Plato's Key <=130M zero-backprop LLM assembly, evaluation, and live demo package."""

from platos_key.config import MAX_TEMP_DISK_BYTES, MAX_TOTAL_PARAMS, BuildConfig, DonorSpec
from platos_key.param_audit import ParameterAudit, audit_package_parameters

__all__ = [
    "MAX_TEMP_DISK_BYTES",
    "MAX_TOTAL_PARAMS",
    "BuildConfig",
    "DonorSpec",
    "ParameterAudit",
    "audit_package_parameters",
]
