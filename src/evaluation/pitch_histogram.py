import numpy as np

def pitch_histogram_similarity(p, q):
    """
    H(p, q) = 1/2 sum(|pi - qi|)
    """
    p = np.array(p)
    q = np.array(q)
    # Ensure they sum to 1 to be proper histograms
    if np.sum(p) > 0: p = p / np.sum(p)
    if np.sum(q) > 0: q = q / np.sum(q)
    
    return 0.5 * np.sum(np.abs(p - q))
