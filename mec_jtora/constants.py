"""Physical and numerical constants for MEC-JTORA (IEEE TNSE).

Strict decimal data-size conventions (addressing Reviewer R5.5):
    1 Byte = 8 bits
    1 KB   = 1e3 Bytes = 8e3 bits
    1 MB   = 1e6 Bytes = 8e6 bits
"""

from __future__ import annotations

import math

# Data unit conversions (decimal SI prefixes per IEEE Transactions convention)
BITS_PER_BYTE: float = 8.0
BYTES_PER_KB: float = 1.0e3
BITS_PER_KB: float = BYTES_PER_KB * BITS_PER_BYTE  # 8.0e3 bits
BYTES_PER_MB: float = 1.0e6
BITS_PER_MB: float = BYTES_PER_MB * BITS_PER_BYTE  # 8.0e6 bits
KB_PER_MB: float = 1.0e3

# Physical constants
SPEED_OF_LIGHT: float = 3.0e8  # m/s
FOUR_PI: float = 4.0 * math.pi
JOULES_TO_MJ: float = 1.0e3
SECONDS_TO_MS: float = 1.0e3

# Reference theoretical physical upper bounds under default parameters
# Offloading communication energy bound: P_{n,max} * \hat{T}_{max} = 0.2 * 0.12 = 0.024 J
DEFAULT_MAX_COMM_ENERGY_J: float = 0.024
# Local computing energy bound: K_n * F_{n,max}^3 * \hat{T}_{max} = 1e-28 * (2.5e9)^3 * 0.12 = 0.1875 J
DEFAULT_MAX_LOCAL_ENERGY_J: float = 0.1875

# Numerical tolerances
EPS: float = 1.0e-12
BISECTION_ITERS: int = 22  # 22 steps gives 0.2 / 2^22 = 4.77e-8 W (< 1e-7) precision on [0, 0.2] W


def kb_to_bits(size_kb: float) -> float:
    """Convert kilobytes (KB) to bits (1 KB = 8e3 bits)."""
    return size_kb * BITS_PER_KB


def kb_to_mb(size_kb: float) -> float:
    """Convert kilobytes (KB) to megabytes (1 MB = 1e3 KB)."""
    return size_kb / KB_PER_MB


def bits_to_mb(size_bits: float) -> float:
    """Convert bits to megabytes (1 MB = 8e6 bits)."""
    return size_bits / BITS_PER_MB


def mb_to_bits(size_mb: float) -> float:
    """Convert megabytes (MB) to bits (1 MB = 8e6 bits)."""
    return size_mb * BITS_PER_MB
