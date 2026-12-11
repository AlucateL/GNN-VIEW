# GNN-VIEW

**Visual Inspection and Explanation of Graph-based Earth-System Models.**

![GNN-VIEW overview: Explore and Inspect the graph before training, Explain model predictions after training](docs/teaser.png)

Code for the paper *GNN-VIEW: Visual Inspection and Explanation of Graph-based Earth-System
Models*, presented at the NeurIPS 2026 Workshop on Advances in Representation Learning for
Earth Observation (REO-2).

GNN-VIEW is an interactive browser-based tool to support the development of graph-based Earth-system models.
It will help you in making sense of the graph structure, and spotting mis-specified graph elements before training, as well as making sense of the model prediction after training.

Remember: it does not provide verdicts about your model, but rather gives you interactive evidence for an easier and more transparent development.

Live demo: <https://gnn-view.ivia.ch>

## What it does

| Mode | Purpose |
|---|---|
| **Explore** | Explore your graph over a projected map. Any encoder-processor-decoder graph, both flat and hierarchical, is supported. |
| **Inspect** | Select a subgraph, then manually set thresholds on node degree and edge length to highlight graph elements of potential interest. |
| **Explain** | Run a model on a chosen timestamp, understand where it fails, then attribute a prediction of interest to the input fields that generated it via attribution-based XAI (Input × Gradient or Integrated Gradients). |

Shipped presets: two ERA5 weather models (GraphCast-like and hierarchical Graph-FM) and one global ocean model (SeaCast), each with its graph, plus a cluster-based ocean graph for structural inspection.

## Getting Started

Requirements: Docker with Compose, about 10 GB of free disk space.

```bash
git clone --recurse-submodules https://github.com/AlucateL/GNN-VIEW.git
cd GNN-VIEW
cp .env.example .env          # optional: add a CARTO key for watermark-free basemap tiles
docker compose up --build
```

The first start downloads the data bundle (about 2.2 GB: graphs, datasets, exported models) into
`backend/data/`. After that:

- Frontend: <http://localhost:3000>
- Backend API and OpenAPI docs: <http://localhost:8080/docs>

Everything runs on CPU. A CUDA GPU is used when present; ocean attribution needs about 17 GB of
GPU memory and is slow on CPU.

### Configuration

Set these in `.env` (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `CARTO_API_KEY` | empty | Key for CARTO basemap tiles. |
| `DATA_DIR` | `./backend/data` | Host folder holding graphs, datasets and models. |
| `DATA_BUNDLE_URL`, `DATA_BUNDLE_SHA256` | published bundle | Where the data comes from. Set the URL empty to skip the download and use your own data. |
| `ENABLE_UPLOADS` | `true` | Upload your own graph (neural-lam, Anemoi or ocean format) or model. |
| `ENABLE_GCS_FETCH` | `false` | Download further ERA5 months on demand. Experimental, ERA5 only. |

Backend settings (devices, memory limits, cache sizes) are listed in
[`backend/src/core/settings.py`](backend/src/core/settings.py).

## Using your own graphs and models

Uploads are on by default in local deployment: graphs from the upload button in Explore mode,
models from the one in Explain mode.

### Graphs

| Format | What to upload |
|---|---|
| [neural-lam](https://github.com/mllam/neural-lam) | The graph folder's `.pt` files. Flat graphs need `grid_lat_lon.pt`, `mesh_lat_lon.pt` and the `g2m`, `m2m`, `m2g` edge indices (feature files optional); hierarchical graphs add `mesh_up_edge_index.pt` and `mesh_down_edge_index.pt`. |
| [Anemoi](https://anemoi.readthedocs.io/projects/graphs/en/latest/) | A single `graph.pt`, flat or with several hidden layers. Name the grid nodes `data` and the hidden layers `hidden` (or `hidden_l0`, `hidden_l1`, …). See [`anemoi/README.md`](anemoi/README.md) for example recipes. |
| Ocean (SeaCast) | The graph folder as produced for SeaCast: edge indices and feature tables, no position files. Limited-area graphs in projected metres also need their Lambert Conformal Conic parameters. |

Anemoi and ocean graphs are converted to the neural-lam layout on upload. Other files in the
folder (plots, `.DS_Store`) are ignored.

### Models

Upload a TorchScript `.pt` file. Any PyTorch model works once it is exported with this interface:

```
model(prev_state, prev_prev_state, forcing) -> next_state
```

For ERA5 models, all tensors are normalized and shaped `(batch, 29040, features)`, on the 1.5°
grid in the node order of the bundle's `grid_lat_lon.pt`:

| Tensor | Features |
|---|---|
| `prev_state`, `prev_prev_state` | 83: the state at *t* and *t*−1, six atmospheric variables on 13 pressure levels followed by five surface variables, in the order of [`neural_lam/constants.py`](https://github.com/mllam/neural-lam/blob/1a6e511cbca63835114f3a90a0b1ff60cb453ac1/neural_lam/constants.py) |
| `forcing` | 15: five forcing fields (cos and sin of day and year progress, top-of-atmosphere radiation) for *t*−1, *t* and *t*+1, concatenated |
| `next_state` (output) | 83: the predicted state at *t*+1 |

Export by tracing the model on zero inputs of these shapes:

```python
import torch

N_GRID, D_STATE, D_FORCING = 29040, 83, 15

class Exportable(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, prev_state, prev_prev_state, forcing):
        return self.model(prev_state, prev_prev_state, forcing)  # (B, N_GRID, D_STATE)

model.eval()
model.requires_grad_(False)  # weights become constants; gradients still flow to the inputs

example = (
    torch.zeros(1, N_GRID, D_STATE),    # prev_state
    torch.zeros(1, N_GRID, D_STATE),    # prev_prev_state
    torch.zeros(1, N_GRID, D_FORCING),  # forcing
)
traced = torch.jit.trace(Exportable(model), example)
torch.jit.save(traced, "my_model.pt")
```

Attribution needs gradients with respect to the inputs, so the forward pass must stay
differentiable. Trained neural-lam models can be exported with
[`backend/data/paper_checkpoints/export_torchscript.py`](backend/data/paper_checkpoints/export_torchscript.py),
or uploaded directly as their Lightning `.ckpt`. Ocean models take an extra atmospheric
forcing input; see [`scripts/export_seacast.py`](scripts/export_seacast.py).

## Repository layout

```
backend/
  src/
    main.py            app wiring and startup
    core/              settings (all environment variables and paths), error handling
    routes/            HTTP endpoints: graphs, models, inference, attributions, health
    services/          graph loading and metrics, model loading, ERA5 and ocean data,
                       inference, attribution, format converters
    db/                Postgres models, CRUD and startup seeding
    fetch_data.py      data bundle download
  neural-lam/          model code (git submodule)
  tests/
frontend/nextjs/
  app/                 Next.js entry
  src/components/gnn/  React components
  src/explorer/        map engine: Leaflet + deck.gl rendering, data fetching, Inspect charts
  src/lib/, src/types/ pure helpers, colour palette, shared types
scripts/               data preparation, model export, benchmarks, developer checks
notebooks/             figure builders for the paper
experiments/           attribution sanity checks reported in the paper
helm/, .gitlab-ci.yml  deployment of the hosted demo (see docs/DEPLOYMENT.md)
```

## Development

```bash
# backend unit tests
cd backend && pip install -r requirements.txt pytest && pytest

# frontend
cd frontend/nextjs && yarn install && yarn lint && yarn build
```

`scripts/api_snapshot.py` records every API response and compares two recordings. Use it before
and after a backend change to confirm behaviour is unchanged. `scripts/ui_snapshot/` does the same
for the frontend: it drives the app through all three modes and the guided tours in Chrome and
compares panels, requests and screenshots.
`scripts/prebuild-check.sh` builds and boots the production images the way the deployment
pipeline does.

## Citation

If you use our work please cite us as follows:

```bibtex
@inproceedings{lucatelli2026gnnview,
  title     = {{GNN-VIEW}: Visual Inspection and Explanation of Graph-based Earth-System Models},
  author    = {Lucatelli, Alessandro and Unterhuber, Ferdinand and Krenzer, Katharina and
               El-Assady, Menna and Soja, Benedikt and Humer, Christina and Oskarsson, Joel},
  booktitle = {NeurIPS 2026 Workshop on Advances in Representation Learning for Earth Observation (REO-2)},
  year      = {2026}
}
```

## Authors

Developed at ETH Zurich by Alessandro Lucatelli, Ferdinand Unterhuber, Katharina Krenzer and Luca Kummer, with the supervision of Joel Oskarsson, Christina Humer, Benedikt Soja and Menna El-Assady.

## License

MIT, see [LICENSE](LICENSE). The neural-lam submodule carries its own license.
