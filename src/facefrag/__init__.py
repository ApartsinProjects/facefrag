"""facefrag: find the face photographs that are easiest to attack, without attacking them."""
from .core import noise_stability
from .scoring import agreement, best_per_person, blend, equal_error_rate, percentile, score

__version__ = "0.3.0"
__all__ = ["noise_stability", "score", "percentile", "best_per_person", "blend", "agreement", "equal_error_rate", "__version__"]
