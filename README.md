# MOIGuide

MOIGuide models how opinions change across related discussions. It represents authors, messages, and discussions as a hypergraph. At each step, users can respond to other users and to simulated bot contacts. The model combines discussion-level estimates into a topic-level consensus.

## Quick start

Use Python 3.10 or later. Run these commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py --data data/data1.json
```

The demo runs on a CPU with the bundled feature vectors. It prints a JSON object containing the simulation settings and consensus trajectory. By default it initializes the model weights and starting opinions from a fixed seed. To use trained weights, pass a compatible checkpoint with `--checkpoint`.

## Inputs

The three de-identified examples are [data1](data/data1.json), [data2](data/data2.json), and [data3](data/data3.json). Pass any one of these files to `--data`. Each file contains relative timestamps, local identifiers, interaction links, and numeric text features. See the [input schema](data/README.md) for field definitions.

## Using the model

- Run `python demo.py --help` for controls such as the number of steps, bot count, contact strategy, and random seed.
- For supervised forecasting, provide your own stance labels in a CSV with columns `event_id,stance`. Run `python train.py --help` for window and checkpoint options.
- The implementation is organized into [feature construction](features.py), [hypergraph encoding](models.py), and [opinion and relationship updates](simulation.py).
