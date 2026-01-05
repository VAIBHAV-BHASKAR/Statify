"""Regression analysis for modeling feature importance."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Optional, Tuple, Union
import warnings

from ..utils.logging import get_logger


logger = get_logger(__name__)


class RegressionSummary:
    """Rich display of regression results."""
    
    def __init__(self, summary_dict: Dict[str, Any]):
        self.__dict__.update(summary_dict)
        self._summary_dict = summary_dict
    
    def __repr__(self) -> str:
        """Pretty print summary."""
        lines = []
        lines.append("=" * 70)
        lines.append("REGRESSION SUMMARY")
        lines.append("=" * 70)
        lines.append("")
        
        # Model info
        lines.append(f"Model: {self.model_type}")
        lines.append(f"N: {self.n_observations}")
        lines.append(f"R²: {self.r_squared:.4f}")
        lines.append(f"Adjusted R²: {self.adj_r_squared:.4f}")
        lines.append(f"F-statistic: {self.f_statistic:.4f} (p={self.f_pvalue:.4f})")
        lines.append("")
        
        # Coefficients
        lines.append("Coefficients:")
        lines.append("-" * 70)
        coef_df = pd.DataFrame({
            'Coefficient': self.coefficients,
            'Std Error': self.std_errors,
            't-statistic': self.t_statistics,
            'p-value': self.p_values,
            'CI Lower': self.ci_lower,
            'CI Upper': self.ci_upper
        })
        lines.append(coef_df.to_string())
        lines.append("")
        
        lines.append("=" * 70)
        
        return "\n".join(lines)
    
    def to_latex(self) -> str:
        """Export to LaTeX table."""
        coef_df = pd.DataFrame({
            'Coefficient': self.coefficients,
            'Std Error': self.std_errors,
            't': self.t_statistics,
            'p-value': self.p_values
        })
        return coef_df.to_latex(float_format="%.4f")


class FeatureImportanceRegression:
    """
    Regression analysis for modeling feature importance.
    
    Models importance as function of feature characteristics:
    Importance ~ variance + correlation + skewness + ...
    
    Parameters
    ----------
    regularization : str or None, default=None
        Regularization method: None, 'ridge', 'lasso', 'elasticnet'
    alpha : float, default=1.0
        Regularization strength
    fit_intercept : bool, default=True
        Whether to fit intercept
    standardize : bool, default=True
        Whether to standardize features
        
    Examples
    --------
    >>> from statfi.statistical import FeatureImportanceRegression
    >>> reg = FeatureImportanceRegression()
    >>> reg.fit(feature_characteristics, mean_importance)
    >>> summary = reg.summary()
    >>> print(summary)
    """
    
    def __init__(
        self,
        regularization: Optional[str] = None,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        standardize: bool = True
    ):
        valid_regularization = [None, 'ridge', 'lasso', 'elasticnet']
        if regularization not in valid_regularization:
            raise ValueError(
                f"regularization must be one of {valid_regularization}, "
                f"got '{regularization}'"
            )
        
        self.regularization = regularization
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.standardize = standardize
        
        # Model will be set during fit
        self.model_ = None
        self.scaler_ = None
        self.feature_names_ = None
        self.is_fitted_ = False
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray
    ) -> 'FeatureImportanceRegression':
        """
        Fit regression model.
        
        Parameters
        ----------
        X : DataFrame or ndarray, shape (n_features, n_predictors)
            Feature characteristics (predictors)
        y : ndarray, shape (n_features,)
            Mean importance scores (response)
            
        Returns
        -------
        self : FeatureImportanceRegression
            Fitted regression model
        """
        # Convert to array if DataFrame
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = X.columns.tolist()
            X = X.values
        else:
            X = np.asarray(X)
            self.feature_names_ = [f"X{i}" for i in range(X.shape[1])]
        
        y = np.asarray(y).ravel()
        
        # Validate shapes
        if X.shape[0] != len(y):
            raise ValueError(
                f"X and y must have same length. Got X: {X.shape[0]}, y: {len(y)}"
            )
        
        # Standardize if requested
        if self.standardize:
            self.scaler_ = StandardScaler()
            X = self.scaler_.fit_transform(X)
        
        # Select model
        if self.regularization is None:
            self.model_ = LinearRegression(fit_intercept=self.fit_intercept)
        elif self.regularization == 'ridge':
            self.model_ = Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept)
        elif self.regularization == 'lasso':
            self.model_ = Lasso(alpha=self.alpha, fit_intercept=self.fit_intercept)
        elif self.regularization == 'elasticnet':
            self.model_ = ElasticNet(alpha=self.alpha, fit_intercept=self.fit_intercept)
        
        # Fit model
        self.model_.fit(X, y)
        
        # Store training data for diagnostics
        self.X_train_ = X
        self.y_train_ = y
        
        self.is_fitted_ = True
        
        logger.info(f"Regression model fitted with {X.shape[1]} predictors")
        
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predict importance from characteristics.
        
        Parameters
        ----------
        X : DataFrame or ndarray
            Feature characteristics
            
        Returns
        -------
        predictions : ndarray
            Predicted importance values
        """
        self._check_is_fitted()
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        else:
            X = np.asarray(X)
        
        if self.standardize:
            X = self.scaler_.transform(X)
        
        return self.model_.predict(X)
    
    def summary(self) -> RegressionSummary:
        """
        Comprehensive regression summary.
        
        Returns
        -------
        summary : RegressionSummary
            Contains coefficients, statistics, and diagnostics
        """
        self._check_is_fitted()
        
        X = self.X_train_
        y = self.y_train_
        n = len(y)
        k = X.shape[1]
        
        # Predictions and residuals
        y_pred = self.model_.predict(X)
        residuals = y - y_pred
        
        # R-squared
        ss_total = np.sum((y - np.mean(y)) ** 2)
        ss_residual = np.sum(residuals ** 2)
        r_squared = 1 - (ss_residual / ss_total)
        
        # Adjusted R-squared
        adj_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k - 1)
        
        # Mean squared error
        mse = ss_residual / (n - k - 1)
        
        # F-statistic
        ss_regression = ss_total - ss_residual
        ms_regression = ss_regression / k
        ms_residual = ss_residual / (n - k - 1)
        f_statistic = ms_regression / ms_residual
        f_pvalue = 1 - stats.f.cdf(f_statistic, k, n - k - 1)
        
        # Coefficients
        coef = self.model_.coef_
        
        # Standard errors (for OLS only)
        if self.regularization is None:
            # Compute (X'X)^-1
            try:
                xtx_inv = np.linalg.inv(X.T @ X)
                var_coef = mse * np.diag(xtx_inv)
                std_errors = np.sqrt(var_coef)
                
                # t-statistics
                t_statistics = coef / std_errors
                
                # p-values
                p_values = 2 * (1 - stats.t.cdf(np.abs(t_statistics), n - k - 1))
                
                # Confidence intervals
                t_critical = stats.t.ppf(0.975, n - k - 1)
                ci_lower = coef - t_critical * std_errors
                ci_upper = coef + t_critical * std_errors
                
            except np.linalg.LinAlgError:
                warnings.warn("Could not compute standard errors (singular matrix)", UserWarning)
                std_errors = np.full(k, np.nan)
                t_statistics = np.full(k, np.nan)
                p_values = np.full(k, np.nan)
                ci_lower = np.full(k, np.nan)
                ci_upper = np.full(k, np.nan)
        else:
            # Regularized regression - no standard errors
            std_errors = np.full(k, np.nan)
            t_statistics = np.full(k, np.nan)
            p_values = np.full(k, np.nan)
            ci_lower = np.full(k, np.nan)
            ci_upper = np.full(k, np.nan)
        
        # Create summary
        summary_dict = {
            'model_type': self.regularization or 'OLS',
            'n_observations': n,
            'n_predictors': k,
            'r_squared': r_squared,
            'adj_r_squared': adj_r_squared,
            'mse': mse,
            'rmse': np.sqrt(mse),
            'f_statistic': f_statistic,
            'f_pvalue': f_pvalue,
            'coefficients': coef,
            'std_errors': std_errors,
            't_statistics': t_statistics,
            'p_values': p_values,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'feature_names': self.feature_names_,
            'intercept': self.model_.intercept_ if self.fit_intercept else 0.0
        }
        
        return RegressionSummary(summary_dict)
    
    def diagnostics(self) -> Dict[str, Any]:
        """
        Comprehensive regression diagnostics.
        
        Returns
        -------
        diagnostics : dict
            Diagnostic measures and plots
        """
        self._check_is_fitted()
        
        X = self.X_train_
        y = self.y_train_
        n = len(y)
        
        # Predictions and residuals
        y_pred = self.model_.predict(X)
        residuals = y - y_pred
        
        # Standardized residuals
        residual_std = np.std(residuals, ddof=1)
        standardized_residuals = residuals / residual_std
        
        # Leverage (hat values)
        try:
            H = X @ np.linalg.inv(X.T @ X) @ X.T
            leverage = np.diag(H)
        except np.linalg.LinAlgError:
            leverage = np.full(n, np.nan)
        
        # Cook's distance
        mse = np.sum(residuals ** 2) / (n - X.shape[1] - 1)
        if not np.isnan(leverage).any():
            cooks_distance = (standardized_residuals ** 2 / X.shape[1]) * \
                            (leverage / (1 - leverage) ** 2)
        else:
            cooks_distance = np.full(n, np.nan)
        
        # DFBETAS (influence on coefficients)
        # Simplified calculation
        influential_threshold = 2 / np.sqrt(n)
        
        diagnostics = {
            'residuals': residuals,
            'standardized_residuals': standardized_residuals,
            'fitted_values': y_pred,
            'leverage': leverage,
            'cooks_distance': cooks_distance,
            'influential_obs': np.where(cooks_distance > 4/n)[0] if not np.isnan(cooks_distance).any() else [],
            'high_leverage': np.where(leverage > 2 * X.shape[1] / n)[0] if not np.isnan(leverage).any() else []
        }
        
        return diagnostics
    
    def check_assumptions(self) -> Dict[str, Any]:
        """
        Check regression assumptions.
        
        Returns
        -------
        assumptions : dict
            Results of assumption checks
        """
        self._check_is_fitted()
        
        diagnostics = self.diagnostics()
        residuals = diagnostics['residuals']
        fitted_values = diagnostics['fitted_values']
        
        assumptions = {}
        
        # 1. Linearity (not directly testable, but check residual patterns)
        assumptions['linearity'] = {
            'note': 'Check residual plots for patterns'
        }
        
        # 2. Independence (Durbin-Watson test)
        dw_stat = np.sum(np.diff(residuals) ** 2) / np.sum(residuals ** 2)
        assumptions['independence'] = {
            'test': 'Durbin-Watson',
            'statistic': float(dw_stat),
            'note': 'Values near 2 indicate no autocorrelation'
        }
        
        # 3. Homoscedasticity (Breusch-Pagan test - simplified)
        # Regress squared residuals on fitted values
        from sklearn.linear_model import LinearRegression as LR
        bp_model = LR()
        bp_model.fit(fitted_values.reshape(-1, 1), residuals ** 2)
        ss_total = np.sum((residuals ** 2 - np.mean(residuals ** 2)) ** 2)
        ss_residual = np.sum((residuals ** 2 - bp_model.predict(fitted_values.reshape(-1, 1))) ** 2)
        bp_stat = (ss_total - ss_residual) / (ss_total / len(residuals))
        bp_pvalue = 1 - stats.chi2.cdf(bp_stat, 1)
        
        assumptions['homoscedasticity'] = {
            'test': 'Breusch-Pagan',
            'statistic': float(bp_stat),
            'p_value': float(bp_pvalue),
            'homoscedastic': bool(bp_pvalue >= 0.05)
        }
        
        # 4. Normality (Shapiro-Wilk and Jarque-Bera tests)
        if len(residuals) >= 3:
            sw_stat, sw_pvalue = stats.shapiro(residuals)
            jb_stat, jb_pvalue = stats.jarque_bera(residuals)
            
            assumptions['normality'] = {
                'shapiro_wilk': {
                    'statistic': float(sw_stat),
                    'p_value': float(sw_pvalue),
                    'normal': bool(sw_pvalue >= 0.05)
                },
                'jarque_bera': {
                    'statistic': float(jb_stat),
                    'p_value': float(jb_pvalue),
                    'normal': bool(jb_pvalue >= 0.05)
                }
            }
        else:
            assumptions['normality'] = {'note': 'Too few observations for test'}
        
        # 5. Multicollinearity (VIF)
        vif = self._compute_vif()
        assumptions['multicollinearity'] = {
            'vif': vif,
            'high_vif_features': [
                self.feature_names_[i] for i, v in enumerate(vif)
                if not np.isnan(v) and v > 10
            ]
        }
        
        return assumptions
    
    def _compute_vif(self) -> np.ndarray:
        """Compute Variance Inflation Factor for each predictor."""
        X = self.X_train_
        n_features = X.shape[1]
        vif = np.zeros(n_features)
        
        for i in range(n_features):
            # Regress feature i on all other features
            X_others = np.delete(X, i, axis=1)
            y_i = X[:, i]
            
            try:
                model = LinearRegression()
                model.fit(X_others, y_i)
                y_pred = model.predict(X_others)
                r_squared = 1 - np.sum((y_i - y_pred) ** 2) / np.sum((y_i - np.mean(y_i)) ** 2)
                vif[i] = 1 / (1 - r_squared) if r_squared < 0.9999 else np.inf
            except:
                vif[i] = np.nan
        
        return vif
    
    def _check_is_fitted(self) -> None:
        """Check if model has been fitted."""
        if not self.is_fitted_:
            raise ValueError("Model has not been fitted. Call fit() first.")


def compute_feature_characteristics(
    X: np.ndarray,
    y: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Compute comprehensive feature characteristics.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Feature matrix
    y : array-like, shape (n_samples,), optional
        Target variable
        
    Returns
    -------
    characteristics : DataFrame
        Feature characteristics with columns:
        - variance, mean, std, skewness, kurtosis
        - target_correlation (if y provided)
        - max_inter_correlation
        - missing_percentage
        - outlier_percentage
        - range, iqr
    """
    from scipy.stats import skew, kurtosis
    
    n_samples, n_features = X.shape
    
    characteristics = []
    
    for i in range(n_features):
        feature = X[:, i]
        
        char = {
            'feature_idx': i,
            'variance': np.var(feature, ddof=1),
            'mean': np.mean(feature),
            'std': np.std(feature, ddof=1),
            'skewness': skew(feature),
            'kurtosis': kurtosis(feature),
            'range': np.ptp(feature),
            'iqr': np.percentile(feature, 75) - np.percentile(feature, 25),
            'missing_pct': 100 * np.sum(np.isnan(feature)) / len(feature)
        }
        
        # Outlier percentage (using IQR method)
        q1 = np.percentile(feature, 25)
        q3 = np.percentile(feature, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = (feature < lower_bound) | (feature > upper_bound)
        char['outlier_pct'] = 100 * np.sum(outliers) / len(feature)
        
        # Target correlation (if y provided)
        if y is not None:
            try:
                char['target_correlation'] = np.corrcoef(feature, y)[0, 1]
            except:
                char['target_correlation'] = np.nan
        
        # Max inter-correlation
        if n_features > 1:
            correlations = []
            for j in range(n_features):
                if i != j:
                    try:
                        corr = np.corrcoef(feature, X[:, j])[0, 1]
                        correlations.append(abs(corr))
                    except:
                        pass
            char['max_inter_correlation'] = max(correlations) if correlations else 0.0
        else:
            char['max_inter_correlation'] = 0.0
        
        characteristics.append(char)
    
    return pd.DataFrame(characteristics)
