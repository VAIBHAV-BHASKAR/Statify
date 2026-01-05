"""
Result dataclasses for Adaptive Sampling module.

Contains ConvergenceReport for storing and presenting
adaptive bootstrap sampling results.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass
class ConvergenceReport:
    """
    Report on adaptive bootstrap convergence.
    
    Attributes
    ----------
    total_samples : int
        Actual number of bootstrap samples used.
    target_samples : int
        Number of samples that fixed sampling would use.
    samples_per_feature : np.ndarray
        Number of samples allocated to each feature. Shape: (n_features,)
    converged_features : List[str]
        Features that met the target precision.
    unconverged_features : List[str]
        Features that did not meet target precision before max_samples.
    iterations : int
        Number of batches/iterations performed.
    efficiency_gain : float
        Percentage reduction in samples compared to fixed sampling.
    convergence_history : List[Dict]
        Per-iteration statistics including CI widths and convergence status.
    feature_names : Optional[List[str]]
        Names of features, if provided.
    target_ci_width : float
        Target confidence interval width used.
    min_samples : int
        Minimum samples configuration.
    max_samples : int
        Maximum samples configuration.
    batch_size : int
        Batch size used for adaptive sampling.
    """
    total_samples: int
    target_samples: int
    samples_per_feature: np.ndarray
    converged_features: List[str]
    unconverged_features: List[str]
    iterations: int
    efficiency_gain: float
    convergence_history: List[Dict]
    feature_names: Optional[List[str]] = None
    target_ci_width: float = 0.1
    min_samples: int = 50
    max_samples: int = 2000
    batch_size: int = 50
    
    def summary(self) -> str:
        """
        Generate a human-readable summary of convergence report.
        
        Returns
        -------
        str
            Summary string describing the adaptive sampling results.
        """
        n_features = len(self.samples_per_feature)
        n_converged = len(self.converged_features)
        n_unconverged = len(self.unconverged_features)
        
        lines = [
            "Adaptive Bootstrap Convergence Report",
            "=" * 40,
            f"Target CI width: {self.target_ci_width}",
            f"Min samples: {self.min_samples}",
            f"Max samples: {self.max_samples}",
            f"Batch size: {self.batch_size}",
            "",
            f"Total samples used: {self.total_samples}",
            f"Target samples (fixed): {self.target_samples}",
            f"Efficiency gain: {self.efficiency_gain:.1f}%",
            f"Iterations: {self.iterations}",
            "",
            f"Converged features: {n_converged}/{n_features}",
            f"Unconverged features: {n_unconverged}/{n_features}",
        ]
        
        if n_unconverged > 0:
            lines.append("")
            lines.append("Warning: Unconverged features:")
            for feat in self.unconverged_features[:10]:
                lines.append(f"  - {feat}")
            if n_unconverged > 10:
                lines.append(f"  ... and {n_unconverged - 10} more")
        
        # Sample allocation summary
        if n_features > 0:
            lines.append("")
            lines.append("Sample allocation:")
            lines.append(f"  Mean samples per feature: {np.mean(self.samples_per_feature):.1f}")
            lines.append(f"  Min samples per feature: {np.min(self.samples_per_feature):.0f}")
            lines.append(f"  Max samples per feature: {np.max(self.samples_per_feature):.0f}")
        
        return "\n".join(lines)
