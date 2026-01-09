"""Logger Configuration"""

import logging
import sys
from pathlib import Path


def setup_logger(name: str, log_file: str = None, level=logging.WARNING) -> logging.Logger:
    """Setup logger with file and console handlers - only shows WARNING and ERROR by default"""
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Only log important messages to console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.WARNING)
    console_format = logging.Formatter(
        '%(levelname)s: %(message)s'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler - logs everything for debugging
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger

