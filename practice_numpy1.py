import time
from typing import List

# Ticket: Optimize Feature Scaling Pipeline
# Requirements
# Refactor into a production-grade implementation using NumPy.
# The implementation must:
# Accept NumPy arrays.
# Be fully vectorized.
# Handle empty input.
# Handle constant arrays safely.
# Include type hints.
# Include docstring.
# Avoid unnecessary memory allocations.
# Return NumPy arrays.
# Raise meaningful exceptions when appropriate.

def normalize(values:List[float])->List[float]:
    minimum=min(values)
    maximum=max(values)
    normalized=[]
    for value in values:
        normalized.append((value-minimum)/(maximum-minimum))
    return normalized

import practice_numpy1 as np
def optimized_normalized(values: np.ndarray) -> np.ndarray:
    """
    Normalize values into the range [0, 1].
    """
    arr = np.asarray(values, dtype=np.float64)

    if arr.size == 0:
        return np.array([], dtype=np.float64)

    minimum = arr.min()
    maximum = arr.max()

    denominator = maximum - minimum

    if denominator == 0:
        return np.zeros_like(arr)

    result = arr.copy()

    result -= minimum
    result /= denominator

    return result
       
values = np.random.rand(1_000_000)
start = time.perf_counter()
normalize(values)
end = time.perf_counter()
print(end-start)
start = time.perf_counter()
optimized_normalized(values)
end = time.perf_counter()
print(end-start)

