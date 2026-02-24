# Models

Neural network models for video anomaly detection using the NVIDIA Cosmos architecture.

## Folder Structure

```
src/models/
├── cosmos_world.py          # Main model - Cosmos-based world model
├── cosmos_world_classifier.py  # Binary success/failure classifier
├── general.py               # Shared utilities and loss functions
├── latent_world.py          # World model for latent state prediction
├── unet_autoencoder.py      # Optional UNet compression layer
├── svd_autoencoder.py       # Optional SVD compression layer
└── legacy/
    └── latent_normalizing_flow.py  # Flow-based density estimation
```

## Primary Model: `cosmos_world.py`

The main model for video anomaly detection. Combines NVIDIA's Cosmos tokenizer with custom world modeling components.

**Architecture:**
```
Input Images → Cosmos Encoder → (Optional Compression) → Latent World → (Optional Decompression) → Cosmos Decoder → Output Images
```

**Key Components:**
- **Cosmos Tokenizer**: NVIDIA's pre-trained image encoder/decoder (Cosmos-0.1-Tokenizer-CI16x16)
- **Optional Compression**: UNet or SVD-based compression for dimensionality reduction
- **Latent World**: Predicts next latent state given current state + action + observation

**Usage:**
```python
from src.models.cosmos_world import CosmosWorld

model = CosmosWorld(lr=1e-4, use_unet=True, use_svd=False)

z_images, z_images_delta, z_images_next, s_images_next_hat = model(
    x_images,  # Dict of input images
    x_obs,     # State observations
    a          # Actions
)
```

## Supporting Models

- **`general.py`** — Shared components: SSIMLoss, ResBlock, SeparableConv2d, data validation
- **`latent_world.py`** — Predicts next latent state using residual blocks and FiLM conditioning
- **`unet_autoencoder.py`** — U-Net compression with skip connections
- **`svd_autoencoder.py`** — SVD-based spatial compression
- **`cosmos_world_classifier.py`** — Binary classifier built on CosmosWorld for success/failure prediction

## Notes

- Cosmos tokenizer requires separate installation: `pip install git+https://github.com/NVIDIA/Cosmos-Tokenizer.git`
- UNet and SVD compression are optional and can be enabled/disabled
