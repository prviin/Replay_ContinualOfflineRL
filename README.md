# Is Forgetting Always Bad? Revisiting Replay in Continual Offline RL

[Paper](https://openreview.net/pdf?id=halYndAWLb)

Run from this directory with Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download and prepare datasets
python prepare.py --download --prepare-transitions

# Train one model
python train.py --env halfcheetah --order simple medium expert --replay-mode high_return --seed 42 --device auto

# Run all experiments
python run.py --device auto

# Save CSV summaries and figures
python aggregate.py
python plot.py
python figures.py
```

Outputs are saved under `results/`: CSV tables, figures, model weights (`.pt`),
and run metadata. Use `--help` to see each script's options.
