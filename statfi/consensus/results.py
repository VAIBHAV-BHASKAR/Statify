"""
Result dataclasses for Consensus Aggregation module.

Contains ConsensusResult and AgreementResult for storing
and presenting multi-model consensus analysis results.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class ConsensusResult:
    """
    Results from multi-model consensus analysis.
    
    Attributes
    ----------
    model_names : List[str]
        Names of the models used in the analysis.
    consensus_importance : np.ndarray
        Aggregated importance scores. Shape: (n_features,)
    consensus_ci : np.ndarray
        Confidence intervals for consensus importance. Shape: (n_features, 2)
    heterogeneity_i2 : np.ndarray
        I² statistic per feature indicating heterogeneity. Shape: (n_features,)
    heterogeneity_q : np.ndarray
        Cochran's Q statistic per feature. Shape: (n_features,)
    heterogeneity_p : np.ndarray
        P-value for heterogeneity test per feature. Shape: (n_features,)
    model_weights : np.ndarray
        Weights assigned to each model. Shape: (n_models, n_features)
    per_model_importance : Dict[str, np.ndarray]
        Importance values per model. Shape per array: (n_features,)
    per_model_ci : Dict[str, np.ndarray]
        Confidence intervals per model. Shape per array: (n_features, 2)
    high_heterogeneity_warning : List[str]
        Features with I² > 75% indicating high heterogeneity.
    feature_names : Optional[List[str]]
        Names of features, if provided.
    meta_method : str
        Meta-analysis method used (e.g., 'reml', 'dl').
    """
    model_names: List[str]
    consensus_importance: np.ndarray
    consensus_ci: np.ndarray
    heterogeneity_i2: np.ndarray
    heterogeneity_q: np.ndarray
    heterogeneity_p: np.ndarray
    model_weights: np.ndarray
    per_model_importance: Dict[str, np.ndarray]
    per_model_ci: Dict[str, np.ndarray]
    high_heterogeneity_warning: List[str]
    feature_names: Optional[List[str]] = None
    meta_method: str = "reml"

    def summary(self) -> str:
        """
        Generate a human-readable summary of consensus results.
        
        Returns
        -------
        str
            Summary string describing the consensus analysis.
        """
        n_models = len(self.model_names)
        n_features = len(self.consensus_importance)
        n_high_het = len(self.high_heterogeneity_warning)
        mean_i2 = np.mean(self.heterogeneity_i2)
        
        lines = [
            "Multi-Model Consensus Results",
            "=" * 40,
            f"Number of models: {n_models}",
            f"Models: {', '.join(self.model_names)}",
            f"Number of features: {n_features}",
            f"Meta-analysis method: {self.meta_method}",
            "",
            f"Mean heterogeneity (I²): {mean_i2:.1f}%",
            f"Features with high heterogeneity (I² > 75%): {n_high_het}/{n_features}",
        ]
        
        if n_high_het > 0:
            lines.append("")
            lines.append("Warning: High heterogeneity features:")
            for feat in self.high_heterogeneity_warning[:10]:  # Limit to first 10
                lines.append(f"  - {feat}")
            if n_high_het > 10:
                lines.append(f"  ... and {n_high_het - 10} more")
        
        # Top 5 features by consensus importance
        lines.append("")
        lines.append("Top 5 features by consensus importance:")
        ranking_df = self.ranking()
        for _, row in ranking_df.head(5).iterrows():
            lines.append(f"  {row['rank']}. {row['feature']}: {row['importance']:.4f} "
                        f"(CI: [{row['ci_lower']:.4f}, {row['ci_upper']:.4f}])")
        
        return "\n".join(lines)
    
    def ranking(self) -> pd.DataFrame:
        """
        Get feature ranking by consensus importance.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with features ranked by consensus importance (descending),
            including importance values, confidence intervals, and heterogeneity.
        """
        n_features = len(self.consensus_importance)
        feature_names = self.feature_names or [f"feature_{i}" for i in range(n_features)]
        
        # Create ranking based on absolute importance (descending)
        sorted_indices = np.argsort(-np.abs(self.consensus_importance))
        
        records = []
        for rank, idx in enumerate(sorted_indices, start=1):
            record = {
                "rank": rank,
                "feature": feature_names[idx],
                "importance": self.consensus_importance[idx],
                "ci_lower": self.consensus_ci[idx, 0],
                "ci_upper": self.consensus_ci[idx, 1],
                "heterogeneity_i2": self.heterogeneity_i2[idx],
                "heterogeneity_q": self.heterogeneity_q[idx],
                "heterogeneity_p": self.heterogeneity_p[idx],
                "high_heterogeneity": feature_names[idx] in self.high_heterogeneity_warning,
            }
            records.append(record)
        
        return pd.DataFrame(records)


@dataclass
class AgreementResult:
    """
    Results from model agreement analysis.
    
    Attributes
    ----------
    rank_correlations : pd.DataFrame
        Pairwise Spearman correlations between model rankings.
    mean_correlation : float
        Mean pairwise correlation across all model pairs.
    consensus_features : List[str]
        Features where all models agree on high/low importance.
    controversial_features : List[str]
        Features where models disagree significantly.
    stability_scores : np.ndarray
        Per-feature stability scores. Shape: (n_features,)
    agreement_matrix : np.ndarray
        Matrix for visualization. Shape: (n_models, n_models)
    feature_names : Optional[List[str]]
        Names of features, if provided.
    consensus_threshold : float
        Threshold used to identify consensus features.
    controversy_threshold : float
        Threshold used to identify controversial features.
    """
    rank_correlations: pd.DataFrame
    mean_correlation: float
    consensus_features: List[str]
    controversial_features: List[str]
    stability_scores: np.ndarray
    agreement_matrix: np.ndarray
    feature_names: Optional[List[str]] = None
    consensus_threshold: float = 0.8
    controversy_threshold: float = 0.5
    
    def summary(self) -> str:
        """
        Generate a human-readable summary of agreement analysis.
        
        Returns
        -------
        str
            Summary string describing the model agreement analysis.
        """
        n_consensus = len(self.consensus_features)
        n_controversial = len(self.controversial_features)
        n_features = len(self.stability_scores)
        
        lines = [
            "Model Agreement Analysis Results",
            "=" * 40,
            f"Mean pairwise correlation: {self.mean_correlation:.3f}",
            f"Consensus threshold: {self.consensus_threshold}",
            f"Controversy threshold: {self.controversy_threshold}",
            "",
            f"Consensus features (high agreement): {n_consensus}/{n_features}",
            f"Controversial features (low agreement): {n_controversial}/{n_features}",
        ]
        
        if n_consensus > 0:
            lines.append("")
            lines.append("Consensus features:")
            for feat in self.consensus_features[:10]:
                lines.append(f"  - {feat}")
            if n_consensus > 10:
                lines.append(f"  ... and {n_consensus - 10} more")
        
        if n_controversial > 0:
            lines.append("")
            lines.append("Controversial features:")
            for feat in self.controversial_features[:10]:
                lines.append(f"  - {feat}")
            if n_controversial > 10:
                lines.append(f"  ... and {n_controversial - 10} more")
        
        return "\n".join(lines)
