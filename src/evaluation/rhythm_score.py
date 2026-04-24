def rhythm_diversity_score(durations):
    """
    Rhythm Diversity Score = #unique durations / #total notes
    """
    if len(durations) == 0:
        return 0.0
    unique_durations = set(durations)
    return len(unique_durations) / len(durations)
