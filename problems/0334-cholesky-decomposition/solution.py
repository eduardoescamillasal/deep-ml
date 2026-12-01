import numpy as np

def cholesky_decomposition(A):
    """
    Perform Cholesky decomposition on a symmetric positive-definite matrix.
    
    Args:
        A: A symmetric positive-definite matrix (2D list or numpy array)
    
    Returns:
        L: Lower triangular matrix such that A = L @ L.T as a 2D list,
           or -1 if decomposition is not possible
    """
    try:
        A = np.array(A, dtype=float)
        if A.ndim != 2 or A.shape[0] == 0:
            return -1
        n, m = A.shape

        if n != m:
            return -1

        if not np.allclose(A, A.T):
            return -1

        L = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1):
                if i == j:
                    s = sum(L[i, k]**2 for k in range(j))
                    val = A[i, i] - s

                    if val <= 0:
                        return -1

                    L[i, i] = np.sqrt(val)
                else:
                    s = sum(L[i, k] * L[j, k] for k in range(j))
                    L[i, j] = (A[i, j] - s) / L[j, j] 
        return L.tolist()
    except (ValueError, TypeError):
        return -1
