import src.utils.logging

# Generic video processing configurations
# FEED_IMAGE_WIDTH = 512
# FEED_IMAGE_HEIGHT = 288
FEED_IMAGE_WIDTH = 384 # 256
FEED_IMAGE_HEIGHT = 208 # 144
FEED_IMAGE_CHANNELS = 3
TEMPORAL_DOWNSCALE = 0.25 # 0.25 means 1/4 of the frames are kept in complex data module 
FEED_IMAGE_SHAPE = (FEED_IMAGE_CHANNELS, FEED_IMAGE_HEIGHT, FEED_IMAGE_WIDTH)

# Generic feed labels - can be overridden per project
FEED_IMAGE_LABELS_TO_USE = [
    "camera_1"
]
NUM_FEEDS = len(FEED_IMAGE_LABELS_TO_USE)

# Model configurations
STATE_OBS_DIM = 47
ACTION_DIM = 31
LATENT_DIM_SINGLE_VIEW = 128
LATENT_DIM_FUSED = 512
LEARNING_RATE = 0.0001

# Training configurations
TRAINING_AND_VALIDATION_BATCH_SIZE = 32

# Weights & Biases configuration
WANDB_ENTITY = None  # Set to your W&B entity name if using W&B
