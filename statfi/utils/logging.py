"""Logging configuration for StatFI."""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = 'statfi',
    level: str = 'INFO',
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Configure logging for StatFI.
    
    Parameters
    ----------
    name : str, default='statfi'
        Logger name
    level : str, default='INFO'
        Logging level: 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'
    log_file : str, optional
        Path to log file. If None, only console logging is used
    format_string : str, optional
        Custom format string for log messages
        
    Returns
    -------
    logger : logging.Logger
        Configured logger
        
    Examples
    --------
    >>> logger = setup_logger('statfi', level='DEBUG')
    >>> logger.info("Starting bootstrap analysis")
    """
    # Get or create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Default format
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(exist_ok=True, parents=True)
        
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.DEBUG)  # Always log debug to file
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = 'statfi') -> logging.Logger:
    """
    Get existing logger or create a new one with default settings.
    
    Parameters
    ----------
    name : str, default='statfi'
        Logger name
        
    Returns
    -------
    logger : logging.Logger
        Logger instance
    """
    logger = logging.getLogger(name)
    
    # If logger has no handlers, set it up with defaults
    if not logger.handlers:
        setup_logger(name=name, level='INFO')
    
    return logger
