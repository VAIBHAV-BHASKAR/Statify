"""Caching utilities for StatFI."""

import os
import pickle
import hashlib
import shutil
from pathlib import Path
from typing import Any, Optional
import warnings


class ResultCache:
    """
    Intelligent caching of bootstrap results.
    
    Parameters
    ----------
    cache_dir : str, default='.statfi_cache'
        Directory for cache files
    max_size_gb : float, default=10
        Maximum cache size in gigabytes
    enabled : bool, default=True
        Whether caching is enabled
        
    Examples
    --------
    >>> cache = ResultCache()
    >>> cache.set('my_key', {'data': [1, 2, 3]})
    >>> result = cache.get('my_key')
    """
    
    def __init__(
        self,
        cache_dir: str = '.statfi_cache',
        max_size_gb: float = 10,
        enabled: bool = True
    ):
        self.cache_dir = Path(cache_dir)
        self.max_size_gb = max_size_gb
        self.enabled = enabled
        
        if self.enabled:
            self.cache_dir.mkdir(exist_ok=True, parents=True)
    
    def _get_cache_path(self, key: str) -> Path:
        """Get path for cache file."""
        # Hash the key to create a valid filename
        key_hash = hashlib.md5(str(key).encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.pkl"
    
    def get(self, key: str) -> Optional[Any]:
        """
        Retrieve value from cache.
        
        Parameters
        ----------
        key : str
            Cache key
            
        Returns
        -------
        value : object or None
            Cached value or None if not found
        """
        if not self.enabled:
            return None
        
        cache_path = self._get_cache_path(key)
        
        if not cache_path.exists():
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            warnings.warn(f"Failed to load cache: {str(e)}", UserWarning)
            return None
    
    def set(self, key: str, value: Any) -> None:
        """
        Store value in cache.
        
        Parameters
        ----------
        key : str
            Cache key
        value : object
            Value to cache
        """
        if not self.enabled:
            return
        
        # Check cache size before adding
        self._check_cache_size()
        
        cache_path = self._get_cache_path(key)
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            warnings.warn(f"Failed to save cache: {str(e)}", UserWarning)
    
    def _check_cache_size(self) -> None:
        """Check cache size and remove old files if needed."""
        if not self.cache_dir.exists():
            return
        
        # Calculate total size
        total_size = sum(
            f.stat().st_size for f in self.cache_dir.glob('*.pkl')
        )
        total_size_gb = total_size / (1024 ** 3)
        
        if total_size_gb > self.max_size_gb:
            # Remove oldest files
            cache_files = sorted(
                self.cache_dir.glob('*.pkl'),
                key=lambda f: f.stat().st_mtime
            )
            
            # Remove oldest 25% of files
            n_to_remove = len(cache_files) // 4
            for f in cache_files[:n_to_remove]:
                try:
                    f.unlink()
                except Exception:
                    pass
            
            warnings.warn(
                f"Cache size exceeded {self.max_size_gb} GB. "
                f"Removed {n_to_remove} old files.",
                UserWarning
            )
    
    def clear(self) -> None:
        """Clear all cached files."""
        if self.cache_dir.exists():
            try:
                shutil.rmtree(self.cache_dir)
                self.cache_dir.mkdir(exist_ok=True)
            except Exception as e:
                warnings.warn(f"Failed to clear cache: {str(e)}", UserWarning)
    
    def get_size(self) -> float:
        """
        Get current cache size in GB.
        
        Returns
        -------
        size : float
            Cache size in gigabytes
        """
        if not self.cache_dir.exists():
            return 0.0
        
        total_size = sum(
            f.stat().st_size for f in self.cache_dir.glob('*.pkl')
        )
        return total_size / (1024 ** 3)
    
    def get_info(self) -> dict:
        """
        Get cache information.
        
        Returns
        -------
        info : dict
            Cache statistics
        """
        if not self.cache_dir.exists():
            return {
                'enabled': self.enabled,
                'size_gb': 0.0,
                'n_files': 0
            }
        
        cache_files = list(self.cache_dir.glob('*.pkl'))
        
        return {
            'enabled': self.enabled,
            'cache_dir': str(self.cache_dir),
            'size_gb': self.get_size(),
            'max_size_gb': self.max_size_gb,
            'n_files': len(cache_files)
        }
