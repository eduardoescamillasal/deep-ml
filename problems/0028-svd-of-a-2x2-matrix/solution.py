import numpy as np

def svd_2x2(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix.
    
    Args:
        A: 2x2 numpy array
    
    Returns:
        U: 2x2 orthogonal matrix (left singular vectors)
        s: 1D array of singular values
        V: 2x2 matrix (right singular vectors)
    """
    # auxiliary values
    y1 = A[1, 0] + A[0, 1]
    x1 = A[0, 0] - A[1, 1]
    y2 = A[1, 0] - A[0, 1]
    x2 = A[0, 0] + A[1, 1]

    h1 = np.sqrt(y1**2 + x1**2)
    h2 = np.sqrt(y2**2 + x2**2)
    s1 = (h1 + h2) / 2.0
    s2 = np.abs(h1 - h2) / 2.0

    #rotation angles
    alpha1 = np.arctan2(y1, x1)
    alpha2 = np.arctan2(y2, x2)

    phi = (alpha1 + alpha2) / 2.0
    theta = (alpha1 - alpha2) / 2.0
    
    def rot_matrix(gamma):
        c, s = np.cos(gamma), np.sin(gamma)
        return np.array([[c, -s], [s, c]] , dtype=float)
        
    
    U = rot_matrix(phi)
    V = rot_matrix(theta).T
    s = np.array([s1, s2])

    if h2 < h1:
        V[1, :] *= -1

    return (U, s, V)