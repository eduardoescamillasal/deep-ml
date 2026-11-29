import numpy as np

def train_bigram_nn(xs, ys, vocab_size, lr=10.0, num_iters=100, alpha=0.0):
    """
    Train a one-layer neural-net bigram language model with full-batch gradient descent.

    Args:
        xs: list[int] of length N - input character indices in [0, vocab_size)
        ys: list[int] of length N - target next-character indices in [0, vocab_size)
        vocab_size: int V - number of distinct characters
        lr: float - learning rate
        num_iters: int - number of gradient descent steps
        alpha: float - L2 regularization strength on mean(W**2)

    Returns:
        list[list[float]] - trained weight matrix W of shape (V, V)
    """
    W = np.zeros((vocab_size, vocab_size),dtype=float)
    N = len(xs)

    X = np.zeros((N, vocab_size), dtype=float)
    X[np.arange(N), xs] = 1.0

    Y = np.zeros((N, vocab_size), dtype=float)
    Y[np.arange(N), ys] = 1.0
   
    for _ in range(num_iters):
        logits = X @ W 
        logits = logits  - np.max(logits, axis=1, keepdims=True)
      
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        
        dl_dW = (1.0 / N) * (X.T @ (probs - Y))+ (2 * alpha / (vocab_size**2))* W 
        W = W - lr * dl_dW
    
    return W