import numpy as np

def pitch_histogram_similarity(P, Q):
    """
    H(p, q) = \frac{1}{2}\sum_{i=1}^{n}|p_i - q_i|
    P, Q are pitch histograms (arrays of size 128 normalized to sum to 1)
    """
    return 0.5 * np.sum(np.abs(P - Q))

def rhythm_diversity_score(durations):
    """
    D_{rhythm} = \frac{\# unique durations}{\# total notes}
    """
    if len(durations) == 0: return 0.0
    unique_durations = len(set(durations))
    return unique_durations / len(durations)

def get_pitch_histogram(tensor_seq):
    """
    Calculates a simple pitch histogram from a sequence of events.
    Assuming the first feature is pitch.
    """
    pitches = tensor_seq[:, 0].numpy()
    hist, _ = np.histogram(pitches, bins=128, range=(0, 128))
    hist = hist / (np.sum(hist) + 1e-8)
    return hist
