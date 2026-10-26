# HDAL-code

Code for the HDAL experiments in the paper.

## Structure

```text
HDAL-code/
├── SMU-Net/
├── GSS/
├── RFNet/
└── mmFormer/
```

Each baseline contains the same five experiment folders:

```text
model-no1-baseline-ce-dice
model-no2-boundary
model-no3-boundary-ubw
model-no4-boundary-apb
model-no5-full-hdal
```

## Experiments

| Folder | Paper setting |
|---|---|
| `model-no1-baseline-ce-dice` | baseline loss: CE + Dice |
| `model-no2-boundary` | CE + Dice + normalized Boundary loss |
| `model-no3-boundary-ubw` | Boundary loss with subregion-level UBW |
| `model-no4-boundary-apb` | Boundary loss with metric-level APB only |
| `model-no5-full-hdal` | full HDAL: Boundary + UBW + APB |

Large trained weights are not included.
