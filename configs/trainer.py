"""Lightning Trainer settings (group trainer: default)."""

import lightning as L
from hydra_zen import builds

# A partial: train() adds max_steps, callbacks, loggers and so on. Any other
# Trainer argument can be set on the command line (trainer.accelerator=cpu).
# precision "auto" is resolved by train(): bf16 where the GPU supports it.
TrainerConfig = builds(
    L.Trainer,
    zen_partial=True,
    accelerator="auto",
    devices=1,
    precision="auto",
    populate_full_signature=False,
)
