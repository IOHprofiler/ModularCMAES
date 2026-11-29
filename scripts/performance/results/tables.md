## Implementations (µs per generation, median)

| implementation | d=2 | d=10 | d=50 | d=100 | d=200 | d=500 | d=1000 |
|---|---|---|---|---|---|---|---|
| modcma (C++) | **2.0 µs** | **5.5 µs** | **82 µs** | **222 µs** | **571 µs** | **2.1 ms** | **6.2 ms** |
| modcma (C++, Eigen only, no LAPACK) | 1.9 µs | 5.5 µs | 82 µs | 229 µs | 944 µs | 7.5 ms | 33.8 ms |
| pycma | 85 µs | 111 µs | 311 µs | 410 µs | 863 µs | 2.6 ms | 7.1 ms |
| cmaes (Optuna) | 44 µs | 75 µs | 344 µs | 864 µs | 3.1 ms | 27.2 ms | 174.0 ms |
| evosax (JAX, jit + scan) | 1.5 µs | 7.1 µs | 182 µs | 513 µs | 1.7 ms | 10.9 ms | 49.3 ms |
| EvoTorch (PyTorch) | 144 µs | 161 µs | 197 µs | 327 µs | 862 µs | 4.6 ms | 13.3 ms |

## Speed-up

| time / time of modcma | d=2 | d=10 | d=50 | d=100 | d=200 | d=500 | d=1000 |
|---|---|---|---|---|---|---|---|
| pycma | 43× | 20× | 3.8× | 1.8× | 1.5× | 1.2× | 1.1× |
| cmaes (Optuna) | 22× | 14× | 4.2× | 3.9× | 5.5× | 13× | 28× |
| evosax (JAX, jit + scan) | 0.8× | 1.3× | 2.2× | 2.3× | 3.0× | 5.2× | 7.9× |
| EvoTorch (PyTorch) | 73× | 29× | 2.4× | 1.5× | 1.5× | 2.2× | 2.1× |

## Matrix adaptations (µs per generation, median)

| implementation | d=2 | d=10 | d=50 | d=100 | d=200 | d=500 | d=1000 |
|---|---|---|---|---|---|---|---|
| COVARIANCE (default) | **2.0 µs** | **5.5 µs** | **82 µs** | **222 µs** | **571 µs** | **2.1 ms** | **6.2 ms** |
| COVARIANCE, Eigen only (no LAPACK) | 1.9 µs | 5.5 µs | 82 µs | 229 µs | 944 µs | 7.5 ms | 33.8 ms |
| COVARIANCE, fast_sampling | 1.8 µs | 5.0 µs | 78 µs | 212 µs | 549 µs | 2.0 ms | 6.0 ms |
| COVARIANCE_NO_EIGV | 1.9 µs | 3.3 µs | 18 µs | 44 µs | 99 µs | 396 µs | 1.4 ms |
| MATRIX (MA-ES) | 1.6 µs | 3.0 µs | 14 µs | 38 µs | 94 µs | 394 µs | 1.3 ms |
| CHOLESKY | 1.8 µs | 3.6 µs | 18 µs | 45 µs | 127 µs | 651 µs | 2.5 ms |
| CMSA | 1.8 µs | 3.3 µs | 18 µs | 53 µs | 125 µs | 530 µs | 2.1 ms |
| NATURAL_GRADIENT (xNES) | 2.1 µs | 4.6 µs | 19 µs | 40 µs | 109 µs | 391 µs | 1.2 ms |
| SEPARABLE | 1.7 µs | 2.9 µs | 10 µs | 27 µs | 62 µs | 136 µs | 294 µs |
| NONE (step size only) | 1.6 µs | 2.7 µs | 10 µs | 26 µs | 53 µs | 133 µs | 291 µs |

## Python objective: vectorized vs per point (µs per generation, median)

| implementation | d=2 | d=10 | d=50 | d=100 | d=200 | d=500 | d=1000 |
|---|---|---|---|---|---|---|---|
| vectorized (one call per generation) | **2.0 µs** | **5.5 µs** | **82 µs** | **222 µs** | **571 µs** | **2.1 ms** | **6.2 ms** |
| one call per point | 5.4 µs | 13 µs | 94 µs | 234 µs | 573 µs | 2.1 ms | 6.1 ms |

## Threads

| threads | generations/s | speed-up |
|---|---|---|
| 1 | 168,435 | 1.00× |
| 2 | 294,684 | 1.75× |
| 4 | 497,096 | 2.95× |
| 6 | 598,088 | 3.55× |
| 8 | 674,426 | 4.00× |
| 10 | 766,736 | 4.55× |
