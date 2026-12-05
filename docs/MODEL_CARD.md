# Model Card: Default Configuration

| | |
|---|---|
| Model | `nemotron-3-nano:4b`, through Ollama |
| Quantization | Q4_K_M |
| Weights license | NVIDIA Open Model License, which allows commercial use |
| Download | 2.8 GB |
| GPU memory | 3.5 GB with the default 32768-token context |

## Measured results

RTX 3050 6 GB laptop GPU, Windows 11, Ollama 0.40.21, 2026-12-04, one run each.

| Test | Result |
|---|---|
| Generation speed | 54 tokens/s, fully on the GPU |
| `isaac eval-toolcalls` | 20/20 correct calls, median 2.0 s |
| `isaac eval evals/golden_v1.jsonl` | 27/33 |

How to read the golden suite score:

- Four of the six failures involve file writes that need human approval, which an unattended run cannot give. The other two ran past the time limit.
- One of those two blocked the model for the seven tasks after it (#107). Those seven were run again separately, and the score uses the second result.

The earlier GAIA Level 1 result with this model is 8/53; see [LIMITATIONS.md](../LIMITATIONS.md).

Run `isaac models recommend` for the best fit on other hardware. [MODELS.md](MODELS.md) lists all presets.
