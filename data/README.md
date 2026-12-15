# Data

Dataset files are never committed: everything in `data/` except this file is gitignored.
Each source below lists its licence, citation and download steps. Check and record the licence
before a dataset is first used.

## Paired head and eye movements in VR (prediction core)

- Paper: Rubow, C., Tsai, C.-H., Brewer, E., Mattson, C., Brown, D. S. & Zhang, H. A dataset of
  paired head and eye movements during visual tasks in virtual environments. *Scientific Data*
  11, 1328 (2024). doi:[10.1038/s41597-024-04184-1](https://doi.org/10.1038/s41597-024-04184-1)
- Data: Rubow, C., Tsai, C.-H., Zhang, H. & Brown, D. S. EyeTrackingVRDataset. Figshare,
  version 5 (2024). doi:[10.6084/m9.figshare.25749378.v5](https://doi.org/10.6084/m9.figshare.25749378.v5)
- Licence: **the data is CC BY 4.0** (figshare record, checked 2026-12-15). The paper itself is
  CC BY-NC-ND 4.0, so we cite it but reuse none of its text or figures.
- Contents: 25 participants (folders `User1` to `User25`), 12 trials each (4 tasks x 3
  repetitions, 90 s each), recorded with a VIVE Pro Eye at about 120 Hz (SD 8.75 Hz). Each
  `User<id>_<Task>_<n>.csv` has a timestamp, then left-eye, right-eye (both in the head frame)
  and head (world frame) direction unit vectors. Blinks are recorded as zero eye vectors. There
  is **no head translation**: see docs/decisions.md. `Object*.csv` files (target paths, users
  21-25) are not used.
- Download: open the figshare page in a browser and click **Download all** (363 MB zip;
  figshare refuses scripted downloads), then unzip into `data/vr_head_eye/` so the user folders
  sit anywhere under it. The loader finds the trial files recursively.
- Local path: `data/vr_head_eye/`

## DriveMotion (vehicle-aware study)

- Source: Hugging Face, `HenryYHW/DriveMotion`
- Licence: CC BY 4.0 for skeleton artifacts, annotations, metadata and code. Context-view clips
  are research-only and are **not used** in this project. To confirm against the dataset card
  before first use.
- Notes: keypoints at 10 Hz.
- Citation: TODO
- Download: TODO
- Local path: `data/drivemotion/`

## DrivFace (tracker checks)

- Source: UCI Machine Learning Repository
- Licence: CC BY 4.0. To confirm against the UCI page before first use.
- Notes: 606 real driving images with eye keypoints. Images of people are never published.
- Citation: TODO
- Download: TODO
- Local path: `data/drivface/`
