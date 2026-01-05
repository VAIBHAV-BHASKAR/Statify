"""
Consensus Aggregation Module for StatFI.

This module provides functionality for aggregating feature importance
across multiple model architectures using meta-analysis techniques.
"""

from statfi.consensus.results import ConsensusResult, AgreementResult
from statfi.consensus.aggregator import ConsensusAggregator

__all__ = [
    "ConsensusAggregator",
    "ConsensusResult",
    "AgreementResult",
]
