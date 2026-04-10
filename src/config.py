"""
Central configuration for the Unsupervised Music Generation project.
All hyperparameters, paths, and settings are defined here.
"""
import os

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_MIDI_DIR = os.path.join(DATA_DIR, "raw_midi")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
SPLIT_DIR = os.path.join(DATA_DIR, "train_test_split")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
GENERATED_MIDI_DIR = os.path.join(OUTPUT_DIR, "generated_midis")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
SURVEY_DIR = os.path.join(OUTPUT_DIR, "survey_results")

# MAESTRO dataset path (adjust as needed)
MAESTRO_DIR = os.path.join(os.path.dirname(PROJECT_ROOT), "maestro-v3.0.0-midi", "maestro-v3.0.0")
MAESTRO_CSV = os.path.join(MAESTRO_DIR, "maestro-v3.0.0.csv")

# ─── MIDI Preprocessing ─────────────────────────────────────────────────────
NUM_PITCHES = 128           # MIDI pitch range (0-127)
STEPS_PER_BAR = 16          # Timing resolution: 16 steps per bar
SAMPLING_RATE = 100         # Piano-roll frames per second (fs for pretty_midi)
SEQUENCE_LENGTH = 64        # Fixed-length window for training
MAX_FILES = 150             # Limit files for faster preprocessing on CPU

# ─── Tokenizer Settings ─────────────────────────────────────────────────────
VOCAB_SIZE = 131            # 128 pitches + PAD(0) + BOS(129) + EOS(130)
PAD_TOKEN = 0
BOS_TOKEN = 129
EOS_TOKEN = 130
TOKEN_SEQ_LENGTH = 64       # Token sequence length for Transformer (matches window size)

# ─── Autoencoder (Task 1) ───────────────────────────────────────────────────
AE_HIDDEN_DIM = 128
AE_LATENT_DIM = 32
AE_NUM_LAYERS = 1
AE_EPOCHS = 20
AE_BATCH_SIZE = 64
AE_LEARNING_RATE = 0.001
AE_NUM_SAMPLES = 5          # Number of MIDI samples to generate

# ─── VAE (Task 2) ───────────────────────────────────────────────────────────
VAE_HIDDEN_DIM = 128
VAE_LATENT_DIM = 32
VAE_NUM_LAYERS = 1
VAE_EPOCHS = 30
VAE_BATCH_SIZE = 64
VAE_LEARNING_RATE = 0.001
VAE_BETA = 0.1              # KL divergence weight
VAE_NUM_SAMPLES = 8         # Number of MIDI samples to generate

# ─── Transformer (Task 3) ───────────────────────────────────────────────────
TF_D_MODEL = 64
TF_NHEAD = 4
TF_NUM_LAYERS = 2
TF_DIM_FF = 128
TF_DROPOUT = 0.1
TF_EPOCHS = 15
TF_BATCH_SIZE = 32
TF_LEARNING_RATE = 0.0005
TF_NUM_SAMPLES = 10         # Number of compositions to generate
TF_GEN_LENGTH = 200         # Length of generated sequences

# ─── RLHF (Task 4) ──────────────────────────────────────────────────────────
RLHF_ITERATIONS = 10
RLHF_SAMPLES_PER_ITER = 5
RLHF_LEARNING_RATE = 0.0001
RLHF_NUM_SAMPLES = 10

# ─── Evaluation ──────────────────────────────────────────────────────────────
EVAL_NUM_SAMPLES = 20       # Samples for metric computation

# Ensure output directories exist
for d in [RAW_MIDI_DIR, PROCESSED_DIR, SPLIT_DIR, GENERATED_MIDI_DIR, PLOTS_DIR, SURVEY_DIR]:
    os.makedirs(d, exist_ok=True)
