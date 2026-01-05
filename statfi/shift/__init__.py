"""
Shift Detection Module for StatFI.

This module provides functionality for detecting temporal and distributional
shifts in feature importance across time windows or subpopulations.
"""

from statfi.shift.results import TemporalShiftResult, GroupShiftResult
from statfi.shift.detector import ShiftDetector

__all__ = [
    "ShiftDetector",
    "TemporalShiftResult",
    "GroupShiftResult",
]
