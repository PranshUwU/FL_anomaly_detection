# Federated Learning for Anomaly / Intrusion Detection in IIoT

Federated learning experiments for detecting anomalies and intrusions across distributed Industrial IoT (IIoT) devices, without sharing raw data between them.

This code supports the paper:

> Desai, P., et al. (2025). *Federated learning-based intrusion detection framework for cyber physical system-based IIoT.* ICMCTC 2025 (IEEE/Springer).

## Idea

In an IIoT setting, each device or site holds its own traffic data and cannot send it to a central server. Instead, each client trains a local model and shares only model weights. A server aggregates the weights into a global model that learns from every client without seeing any raw data.

```
 Device 1 ──┐
 Device 2 ──┤   local weights    ┌────────────┐
 Device 3 ──┼──────────────────▶ │ Aggregator │ ──▶ global model ──▶ back to devices
 Device 4 ──┤                    └────────────┘
 Device 5 ──┘
```

## What is in this repo

| File | Purpose |
|---|---|
| `Main.ipynb` | Main pipeline: preprocessing, per-device LSTM training, weight aggregation, evaluation |
| `Diff_Optim.ipynb` | Experiment comparing different optimizers |
| `Diff_epoch.ipynb` | Experiment comparing different numbers of local epochs |

The notebooks expect an IIoT intrusion dataset as CSV, which is **not included** in the repo. They also split the data across 5 simulated devices.

## Method (as implemented in the notebooks)

1. Preprocess the data (missing values, categorical encoding, normalization).
2. Split it across 5 simulated devices.
3. Train an LSTM classifier locally on each device (TensorFlow/Keras and PyTorch).
4. Aggregate the device weights into a global model (federated averaging).
5. Evaluate the global model on held-out data.

## Limitations and next steps

This is the original research code, kept as a reference implementation. Planned upgrades:

- [ ] Replace the private dataset with the public **Edge-IIoTset** benchmark so results can be reproduced
- [ ] Non-IID client splits (realistic heterogeneity) and FedProx-style aggregation
- [ ] Robustness to malicious clients and concept drift
- [ ] Comparison to a centralized baseline
- [ ] `requirements.txt` and a runnable script

## Requirements

Python 3.x, PyTorch, TensorFlow/Keras, pandas, NumPy, scikit-learn, Matplotlib, Seaborn.

## Citation

If you use this work, please cite the ICMCTC 2025 paper above.
