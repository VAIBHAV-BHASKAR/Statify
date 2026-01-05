"""Parallel execution utilities for StatFI."""

import numpy as np
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from typing import Callable, Iterable, Any, List
import warnings


class ParallelExecutor:
    """
    Wrapper for joblib with enhanced features.
    
    Parameters
    ----------
    n_jobs : int, default=-1
        Number of parallel jobs. -1 uses all CPUs
    backend : str, default='loky'
        Joblib backend: 'loky', 'threading', 'multiprocessing'
    verbose : int, default=0
        Verbosity level for joblib
    show_progress : bool, default=True
        Whether to show progress bar
        
    Examples
    --------
    >>> executor = ParallelExecutor(n_jobs=4)
    >>> results = executor.map(lambda x: x**2, range(100))
    """
    
    def __init__(
        self,
        n_jobs: int = -1,
        backend: str = 'loky',
        verbose: int = 0,
        show_progress: bool = True
    ):
        self.n_jobs = n_jobs
        self.backend = backend
        self.verbose = verbose
        self.show_progress = show_progress
        
        # Validate backend
        valid_backends = ['loky', 'threading', 'multiprocessing']
        if backend not in valid_backends:
            warnings.warn(
                f"Unknown backend '{backend}', using 'loky'",
                UserWarning
            )
            self.backend = 'loky'
    
    def map(
        self,
        func: Callable,
        iterable: Iterable,
        desc: str = "Processing"
    ) -> List[Any]:
        """
        Parallel map with progress bar.
        
        Parameters
        ----------
        func : callable
            Function to apply
        iterable : iterable
            Items to process
        desc : str, default="Processing"
            Description for progress bar
            
        Returns
        -------
        results : list
            Results from applying func to each item
        """
        iterable_list = list(iterable)
        n_items = len(iterable_list)
        
        if n_items == 0:
            return []
        
        # Use single thread for small tasks
        if n_items < 10 or self.n_jobs == 1:
            if self.show_progress:
                return [func(item) for item in tqdm(iterable_list, desc=desc)]
            else:
                return [func(item) for item in iterable_list]
        
        # Parallel execution
        if self.show_progress:
            # Manually handle progress bar
            results = []
            with tqdm(total=n_items, desc=desc) as pbar:
                # Process in batches to update progress
                batch_size = max(1, n_items // (self.n_jobs * 4))
                for i in range(0, n_items, batch_size):
                    batch = iterable_list[i:i+batch_size]
                    batch_results = Parallel(
                        n_jobs=self.n_jobs,
                        backend=self.backend,
                        verbose=0
                    )(delayed(func)(item) for item in batch)
                    results.extend(batch_results)
                    pbar.update(len(batch))
            return results
        else:
            return Parallel(
                n_jobs=self.n_jobs,
                backend=self.backend,
                verbose=self.verbose
            )(delayed(func)(item) for item in iterable_list)
    
    def starmap(
        self,
        func: Callable,
        iterable: Iterable,
        desc: str = "Processing"
    ) -> List[Any]:
        """
        Parallel starmap (for functions with multiple arguments).
        
        Parameters
        ----------
        func : callable
            Function to apply
        iterable : iterable of tuples
            Arguments for each function call
        desc : str
            Description for progress bar
            
        Returns
        -------
        results : list
            Results
        """
        return self.map(lambda args: func(*args), iterable, desc=desc)


def parallel_bootstrap(
    func: Callable,
    n_iterations: int,
    n_jobs: int = -1,
    desc: str = "Bootstrap"
) -> np.ndarray:
    """
    Run bootstrap iterations in parallel.
    
    Parameters
    ----------
    func : callable
        Function that performs one bootstrap iteration
    n_iterations : int
        Number of bootstrap iterations
    n_jobs : int, default=-1
        Number of parallel jobs
    desc : str
        Description for progress bar
        
    Returns
    -------
    results : ndarray
        Bootstrap results
    """
    executor = ParallelExecutor(n_jobs=n_jobs, show_progress=True)
    results = executor.map(func, range(n_iterations), desc=desc)
    return np.array(results)
