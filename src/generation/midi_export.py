"""
MIDI Export: Converts piano-roll arrays and token sequences back to MIDI files.
Uses pretty_midi for MIDI file creation.
"""
import os
import sys
import numpy as np
import pretty_midi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import GENERATED_MIDI_DIR


def piano_roll_to_midi(piano_roll, output_path, fs=16, program=0, tempo=120):
    """
    Convert a piano-roll matrix to a MIDI file.
    
    Args:
        piano_roll: numpy array of shape (128, T) with values in [0, 1]
        output_path: path to save the MIDI file
        fs: timesteps per second (frames per second)
        program: MIDI program number (0 = piano)
        tempo: BPM
    """
    # Ensure shape is (128, T)
    if piano_roll.shape[0] != 128 and piano_roll.shape[1] == 128:
        piano_roll = piano_roll.T
    
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    instrument = pretty_midi.Instrument(program=program, name='Piano')
    
    # Binarize
    binary = (piano_roll > 0.3).astype(int)
    
    for pitch in range(128):
        # Find note on/off events
        changes = np.diff(binary[pitch], prepend=0, append=0)
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]
        
        for s, e in zip(starts, ends):
            start_time = s / fs
            end_time = e / fs
            # Minimum note duration
            if end_time - start_time < 0.05:
                end_time = start_time + 0.05
            
            note = pretty_midi.Note(
                velocity=80,
                pitch=pitch,
                start=start_time,
                end=end_time
            )
            instrument.notes.append(note)
    
    midi.instruments.append(instrument)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    midi.write(output_path)
    return output_path


def tokens_to_midi(tokens, output_path, tempo=120, note_duration=0.25):
    """
    Convert a token sequence to a MIDI file.
    Each token represents a pitch at a specific time step.
    
    Args:
        tokens: numpy array of pitch tokens (0 = silence, 1-128 = pitch)
        output_path: path to save MIDI
        tempo: BPM
        note_duration: duration of each note in seconds
    """
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    instrument = pretty_midi.Instrument(program=0, name='Piano')
    
    current_time = 0.0
    step_duration = 60.0 / tempo / 4  # 16th note duration
    
    prev_token = -1
    note_start = 0.0
    
    for i, token in enumerate(tokens):
        token = int(token)
        
        if token > 0 and token <= 128:
            pitch = token - 1  # Convert back from token to MIDI pitch
            
            if token != prev_token:
                # End previous note if different
                if prev_token > 0:
                    note = pretty_midi.Note(
                        velocity=80,
                        pitch=prev_token - 1,
                        start=note_start,
                        end=current_time
                    )
                    if note.end - note.start >= 0.02:
                        instrument.notes.append(note)
                note_start = current_time
            
            prev_token = token
        else:
            # Silence - end any active note
            if prev_token > 0:
                note = pretty_midi.Note(
                    velocity=80,
                    pitch=prev_token - 1,
                    start=note_start,
                    end=current_time
                )
                if note.end - note.start >= 0.02:
                    instrument.notes.append(note)
            prev_token = -1
        
        current_time += step_duration
    
    # End last note
    if prev_token > 0:
        note = pretty_midi.Note(
            velocity=80,
            pitch=prev_token - 1,
            start=note_start,
            end=current_time
        )
        if note.end - note.start >= 0.02:
            instrument.notes.append(note)
    
    midi.instruments.append(instrument)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    midi.write(output_path)
    return output_path


if __name__ == "__main__":
    # Test piano-roll export
    test_pr = np.zeros((128, 64), dtype=np.float32)
    # Create a simple scale
    for i, pitch in enumerate(range(60, 72)):
        test_pr[pitch, i*5:(i+1)*5] = 1.0
    
    out = piano_roll_to_midi(test_pr, os.path.join(GENERATED_MIDI_DIR, "test_export.mid"))
    print(f"Test MIDI saved to {out}")
    
    # Test token export
    test_tokens = np.array([60, 62, 64, 65, 67, 69, 71, 72, 0, 0, 72, 71, 69, 67, 65, 64, 62, 60])
    out2 = tokens_to_midi(test_tokens, os.path.join(GENERATED_MIDI_DIR, "test_token_export.mid"))
    print(f"Test token MIDI saved to {out2}")
