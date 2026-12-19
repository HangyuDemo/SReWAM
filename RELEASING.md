# SReWAM release checklist

1. The previous release notes record a historical W&B credential exposure. Confirm that the owner has
   revoked or rotated that credential and approved the history for publication. Source changes on a
   branch leave earlier Git objects in place.
2. Review the release diff for credentials, local paths, and large artifacts. Model weights, data,
   logs, profiles, and rollout output belong outside Git.
3. Run `python -m pytest -q` and a training and simulator smoke test in the Linux/CUDA environment from
   the README. Record the checkpoint, software versions, and expected action stride with results.
4. Before announcing a downloadable SReWAM checkpoint, verify the public link, checksum, and saved
   run metadata, then load the published files in a fresh environment.
5. Review third-party asset licenses separately from this repository's MIT code license.
