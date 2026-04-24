import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_MIDI_DIR = r"D:\cse425\data\raw_midi\train_1"
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
TRAIN_TEST_SPLIT_DIR = os.path.join(DATA_DIR, 'train_test_split')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
GENERATED_MIDIS_DIR = os.path.join(OUTPUTS_DIR, 'generated_midis')
PLOTS_DIR = os.path.join(OUTPUTS_DIR, 'plots')
SURVEY_RESULTS_DIR = os.path.join(OUTPUTS_DIR, 'survey_results')

# Generate outputs dir if not exist
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(TRAIN_TEST_SPLIT_DIR, exist_ok=True)
os.makedirs(GENERATED_MIDIS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(SURVEY_RESULTS_DIR, exist_ok=True)

# Training config
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10  # Reduced to 10 for initial test

# MIDI Parsing config
STEPS_PER_BAR = 16
SEQUENCE_LENGTH = 128  # e.g. 128 sixteenth notes (8 bars)
NOTE_MIN = 21  # A0
NOTE_MAX = 108  # C8
NUM_NOTES = NOTE_MAX - NOTE_MIN + 1
INPUT_DIM = 4

# Model parameters
HIDDEN_DIM = 64
NUM_LAYERS = 2
