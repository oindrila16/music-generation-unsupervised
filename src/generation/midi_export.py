import pretty_midi
import numpy as np
import os

def export_tensor_to_midi(tensor, output_path):
    """
    Converts a [seq_len, 4] tensor back to .mid file.
    Assumes tensor columns: [pitch, velocity, duration, time_shift] 
    (All normalized [0,1], except maybe duration/time_shift roughly clipped to 5s)
    """
    tensor_np = tensor.cpu().detach().numpy()
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0) # Piano
    
    current_time = 0.0
    for row in tensor_np:
        pitch = int(np.clip(row[0] * 127.0, 0, 127))
        velocity = int(np.clip(row[1] * 127.0, 0, 127))
        duration = float(np.clip(row[2], 0.1, 5.0))
        time_shift = float(np.clip(row[3], 0.0, 5.0))
        
        current_time += time_shift
        start = current_time
        end = start + duration
        
        if velocity > 0:
            note = pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end)
            inst.notes.append(note)
            
    pm.instruments.append(inst)
    pm.write(output_path)
