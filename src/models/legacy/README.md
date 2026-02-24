# Legacy Models

Alternative model architectures for research and comparison.

## Available Models

### `latent_normalizing_flow.py`
Flow-based density estimation for anomaly detection via likelihood.

```python
from src.models.legacy.latent_normalizing_flow import LatentNormalizingFlow

model = LatentNormalizingFlow(
    input_shape=(16, 5, 10),
    latent_dim=128,
    num_flow_layers=5
)
```
