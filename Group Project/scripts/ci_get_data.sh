#!/usr/bin/env bash
# Get the versioned data and the current model for a CI run of the Task 3 pipeline.
#   full    : dvc pull from the DagsHub remote (data/raw, data/new, model, cached artefacts)
#   offline : no DVC credentials -> rebuild the synthetic datasets from data/specs/ (they are
#             deterministic) and let `dvc repro` rebuild missing outputs
# Either way the data must match the versions recorded in data/raw.dvc and data/new.dvc.
set -euo pipefail
MODE="${1:-offline}"
if [ "$MODE" = "full" ]; then
  if ! dvc pull; then
    echo "::warning::dvc pull incomplete - rebuilding missing datasets from data/specs"
    python -m src.mlops.make_dataset --all
  fi
else
  python -m src.mlops.make_dataset --all
fi
if [ ! -d data/raw ]; then
  echo "::warning::data/raw missing after dvc pull - rebuilding the datasets from data/specs"
  python -m src.mlops.make_dataset --all
fi
mkdir -p data/new
# hash the data and put it in the local DVC cache; the pointer files must not change
dvc commit --force data/raw.dvc data/new.dvc
if ! git diff --quiet -- data/raw.dvc data/new.dvc; then
  git --no-pager diff -- data/raw.dvc data/new.dvc
  echo "::error::data does not match the versions recorded in data/raw.dvc / data/new.dvc"
  exit 1
fi
echo "Data version check passed: $(grep -h 'md5:' data/raw.dvc data/new.dvc | tr -s ' ' | tr '\n' ' ')"
dvc status || true
