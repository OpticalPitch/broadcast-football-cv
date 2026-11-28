# CVAT: install, start and stop

CVAT is where boxes are corrected by hand, for A6 (closed, [../archive/a6-detector-dataset.md](../archive/a6-detector-dataset.md)) and for the SoccerTrack v2 labelling ([soccertrack-labelling.md](soccertrack-labelling.md)). CVAT Community, self-hosted in Docker, MIT (row in [../licensing.md](../licensing.md)). It runs from its own checkout outside this repo (`~/Dev/cvat` here); no code here imports it. Moved here from the A6 runbook on 2026-11-28, unchanged.

## Install (once)

On Apple Silicon with OrbStack as Docker:

```
open -a OrbStack
git clone https://github.com/cvat-ai/cvat ~/Dev/cvat
cd ~/Dev/cvat
git checkout $(git tag --sort=-v:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -1)
```

Installed here: v2.83.0. Its `cvat/server` and `cvat/ui` images exist for amd64 only, so on Apple Silicon `docker compose up` stops with `no matching manifest for linux/arm64/v8`. Put this file into `~/Dev/cvat/docker-compose.override.yml`; `docker compose` reads it by itself and runs those services under Rosetta:

```yaml
# Local: cvat/server and cvat/ui ship amd64 only; run them under Rosetta on Apple Silicon.
services:
  cvat_server:
    platform: linux/amd64
  cvat_ui:
    platform: linux/amd64
  cvat_worker_annotation:
    platform: linux/amd64
  cvat_worker_chunks:
    platform: linux/amd64
  cvat_worker_consensus:
    platform: linux/amd64
  cvat_worker_export:
    platform: linux/amd64
  cvat_worker_import:
    platform: linux/amd64
  cvat_worker_quality_reports:
    platform: linux/amd64
  cvat_worker_utils:
    platform: linux/amd64
  cvat_worker_webhooks:
    platform: linux/amd64
```

The list is for v2.83.0. Another version can name other services; list the ones on the `cvat/server` and `cvat/ui` images with `docker compose config --images` and `docker compose config --services`.

Then start it and create a user (any name and password; both stay on this machine):

```
docker compose up -d
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

CVAT is at http://localhost:8080. The first start runs database migrations; the page answers before the API does.

## Start and stop

```
open -a OrbStack && cd ~/Dev/cvat && docker compose up -d    # start
cd ~/Dev/cvat && docker compose stop                          # stop; projects, tasks and labels stay
```

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `no matching manifest for linux/arm64/v8` | CVAT images are amd64 only | the compose override above |
| `failed to connect to the docker API ... orbstack` | OrbStack not running | `open -a OrbStack` |
| `No such container: cvat_server` | CVAT did not start | `docker compose up -d` in `~/Dev/cvat` |
