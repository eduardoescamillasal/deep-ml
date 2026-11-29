import numpy as np

def mlp_forward_loss(X, Y, C, W1, b1, W2, b2):
    """
    Forward pass of an MLP character-level language model.
    Returns mean cross-entropy loss as a float.
    """
    # X (N, block_size)
    # Y (N,)
    # C (vocab_size, emb_dim)
    # W1 (block_size * emb_dim, hidden)
    # b1 (hidden,)
    # W2 (hidden, vocab_size)
    # b2 (vocab_size,)
    N = X.shape[0]
    flatten = C[X].reshape(N, -1)
    h = np.tanh(flatten @ W1 + b1)
    logits = h @ W2 + b2
    logits -= np.max(logits, axis=1, keepdims=True)
    counts = np.exp(logits) 
    probs = counts / counts.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), Y]).mean()
    return float(loss)
