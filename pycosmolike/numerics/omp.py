"""OpenMP's runtime library (omp.h) as CosmoLike calls it, for the serial translation.

Stands for the runtime calls by their C names (README, Conventions: Outside libraries). The translation runs every
parallel loop in order, in one thread (its pragmas are comments), so the runtime is that of a one-thread team: the
maximum number of threads is 1 and the thread number 0, whatever omp_set_num_threads asked for. A C build run with
more threads sizes its per-thread work arrays by omp_get_max_threads(), so its tables can differ in size, not in
value, from the Python's.
"""


def omp_get_max_threads() -> int:
    """The number of threads a parallel region would use: 1, the translation being serial."""
    return 1


def omp_get_thread_num() -> int:
    """The calling thread's number in its team: 0, the translation being serial."""
    return 0


def omp_set_num_threads(num_threads: int) -> None:
    """Set the number of threads for later parallel regions: nothing here, since the translation runs in one thread
    (omp_get_max_threads stays 1)."""
    return None
