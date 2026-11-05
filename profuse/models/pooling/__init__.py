from .base import BasePooling, MeanPooling, SumPooling, MaxPooling
from .attention import MultiHeadAttentionPooling


def get_pooling_module(pooling_type: str, **kwargs) -> BasePooling:
    """Factory function to create pooling modules.
    
    Args:
        pooling_type: Type of pooling ('mean', 'sum', 'max', 'attention', 'weighted')
        **kwargs: Additional arguments for the pooling module
        
    Returns:
        Configured pooling module
    """
    if pooling_type == "mean":
        return MeanPooling(**kwargs)
    elif pooling_type == "sum":
        return SumPooling(**kwargs)
    elif pooling_type == "max":
        return MaxPooling(**kwargs)
    elif pooling_type == "attention":
        return MultiHeadAttentionPooling(**kwargs)
    else:
        raise ValueError(f"Unsupported pooling type: {pooling_type}") 
