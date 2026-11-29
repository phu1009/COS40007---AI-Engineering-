# data/

Datasets are **not** stored in Git. Their versions are tracked with DVC (`dvc pull` after access is granted).

| Dataset | Access |
|---|---|
| CelebA-Spoof | Download from the official project page (non-commercial research licence) |
| Replay-Attack | Requested by the tutor under the Idiap EULA |
| Pi-camera sanity set | Collected with written consent; kept in the team's private storage only |

## DVC-tracked data in this repository (Group Task 3)

| Pointer | Content |
|---|---|
| `raw.dvc` → `data/raw/` | Base set used by the retraining pipeline (synthetic stand-in, 1,800 images, subject-disjoint train/val/test, frozen test hash in `frozen_test.sha256`) |
| `new.dvc` → `data/new/<batch>/` | New-data batches pushed after deployment (each: `images.npy` + `manifest.csv`) |
| `specs/*.yaml` | Generation recipe of every synthetic batch (kept in Git) |

`dvc pull` downloads them from the DagsHub remote. See `docs/mlops/README.md`.
