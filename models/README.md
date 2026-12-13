# Model checkpoints

The retained runtime and continuation checkpoints are described in
`checkpoints.json`. Their binaries live under `artifacts/checkpoints/` and are
versioned with Git LFS. A normal clone therefore needs Git LFS installed and
must fetch the objects before running model-backed workflows:

```powershell
git lfs install
git lfs pull
```

The manifest records a SHA-256 digest for every file so the checked-out LFS
objects can be verified independently. The public checkpoints omit local
training paths from their metadata.

Verify all local files and their model contracts with:

```powershell
python scripts/verify_checkpoints.py
```

The vehicle model's ordered 12-channel contract is:

1. `ground_occ`
2. `ground_shadow`
3. `ground_edt`
4. `shadow_edt`
5. `veh_width_hole`
6. `veh_h_p05`
7. `veh_h_p95`
8. `veh_h_span`
9. `veh_sobel`
10. `veh_h_p95_hillshade_multi`
11. `dtm_slope`
12. `all_density`

Inference must use this exact order. The runtime also validates it against the
checkpoint metadata before executing the model.
