# Docker

One `Dockerfile` (repository root) with three stages, built from `uv.lock` so versions are exact
(D-067):

| Stage | What it is | Make target |
|---|---|---|
| `builder` | the virtualenv: dependencies first (cached), then the project, no dev tools | (internal) |
| `runtime` | the default image: Python, the virtualenv, `configs/` and `docs/`, non-root user `app` | `make docker-build` |
| `test` | `builder` plus dev tools and git, runs `pytest` | `make docker-test` |

```bash
make docker-build      # first build about 10-20 minutes; the image is a few GB, mostly PyTorch
make docker-forecast   # the production forecast inside the image, every stage rerun
make docker-test       # the full test suite inside the test image
```

**Nothing private goes into the image.** `data/`, `reports/`, `mlflow.db` and `mlartifacts/` are
excluded by `.dockerignore` and mounted at run time, so the image can be shared without the M5
data, and results land in your working copy. `make docker-forecast` runs the container as your
own user (`--user $(id -u):$(id -g)`), so the files it writes belong to you.

**The image knows its commit.** It has no `.git` folder, so `make docker-build` passes the commit
and whether tracked files were changed (`GIT_COMMIT`, `GIT_DIRTY`). Inside the container these
feed the same provenance tags and pipeline cache keys as a local run; an image built from
uncommitted changes never reuses cached stages. Without them the commit is `unknown` and caching
is off.

`configs/lightgbm_tuned.yaml` (written by `make tune`) must exist when the image is built: the
production forecast reads it.
