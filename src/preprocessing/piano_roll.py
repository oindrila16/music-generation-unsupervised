import pretty_midi
import numpy as np

def extract_midi_features(midi_path, sequence_length=128):
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception as e:
        return None
        
    notes = []
    for instrument in pm.instruments:
        if not instrument.is_drum:
            for note in instrument.notes:
                # pitch, velocity, start, end
                notes.append([note.pitch, note.velocity, note.start, note.end])
                
    if len(notes) == 0:
        return None
        
    # Sort by start time
    notes.sort(key=lambda x: x[2])
    
    features = []
    prev_start = 0.0
    for n in notes:
        pitch = n[0] / 127.0  # Normalize
        velocity = n[1] / 127.0
        duration = n[3] - n[2]
        time_shift = n[2] - prev_start
        prev_start = n[2]
        
        # Clip max duration/time_shift mostly for robustness
        duration = min(duration, 5.0)
        time_shift = min(time_shift, 5.0)
        
        features.append([pitch, velocity, duration, time_shift])
        
    if len(features) < sequence_length:
        # Pad with zeros
        while len(features) < sequence_length:
            features.append([0.0, 0.0, 0.0, 0.0])
            
    # Return exactly sequence_length
    return np.array(features[:sequence_length], dtype=np.float32)
