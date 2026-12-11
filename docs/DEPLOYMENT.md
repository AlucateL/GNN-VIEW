# Deployment of the hosted demo

This describes how <https://gnn-view.ivia.ch> is deployed. It is a reference, not a
requirement: to run the tool yourself, `docker compose up` (see the README) is enough.

## Pieces

| File | Role |
|---|---|
| `backend/Dockerfile`, `frontend/Dockerfile` | Multi-stage images. `base` is the development target used by Compose; `production` is what gets deployed. |
| `.gitlab-ci.yml` | Builds both `production` images with Buildah on pushes to `main`, pushes them to a registry, and runs `helm upgrade`. |
| `helm/values.yaml` | Values for a generic application chart: probes, resources, GPU memory reservation, the data volume, and the data bundle location. |
| `scripts/prebuild-check.sh` | Reproduces the image build and a cluster-like boot locally, before pushing. |

## How production differs from Compose

- Source is copied into the image; there is no reload.
- The backend installs CUDA wheels and runs on a shared GPU, capped by `VRAM_LIMIT_MIB`.
- Data lives on a persistent volume mounted at `/usr/data`. On first boot `fetch_data.py`
  fills it from `DATA_BUNDLE_URL`; the checksum doubles as the data version.
- The three timeline files are baked into the image (`BUNDLED_TIMELINE_DIR`), so they stay
  in step with the code that reads them.
- The frontend reads `BACKEND_URL` and `CARTO_API_KEY` at request time, so one image serves
  any hostname.

## Adapting it

The pipeline assumes a GitLab runner with access to a Kubernetes cluster and an OCI registry,
and a chart that understands the keys in `helm/values.yaml`. For another platform, keep the
two `production` images and supply the same environment: Postgres connection variables,
`CORS_ORIGINS` for the backend, `BACKEND_URL` for the frontend, and a writable `/usr/data`.

## Publishing new data

Pack the folder that mirrors `/usr/data`, upload it, and update `DATA_BUNDLE_URL` and
`DATA_BUNDLE_SHA256` in `helm/values.yaml` and in `docker-compose.yml`.
