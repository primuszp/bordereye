# WiSAR data lineage audit

## Verified on all local full strips

`benchmark.label_audit` independently parses original label text, compares IDs,
row order, object counts and canonicalized coordinates to every NPZ.
All 1372 training strips (34835 objects) and 1261 benchmark validation strips
(33107 objects) match the existing canonicalization at float32 precision.
No missing or extra label rows were found. Results: `paper_audit_v1/label_fidelity.json`.

**Critical protocol distinction:** the existing ingestion swaps length and width
when length < width and adds pi/2 to yaw. This occurred for 10901 training and
10965 benchmark objects. Physical cuboids are preserved, but official aligned
scale IoU and yaw error are not invariant to changing only GT representation.
Previous upstream parity used NPZ GT, so it did NOT establish parity with original
label conventions. Use the raw-label comparison before claiming the NDS rank.
Do not use ground truth to choose an equivalent prediction representation.

## Current source trace (not yet historical rebuild verification)

`generate_full_strips` builds bounds from raw XYZ extents; CSF ground detection
and DTM derive HAG. `build_generic_v2` receives XYZ/HAG/cell/bounds, not labels.
The `veh_*` prefix denotes a HAG band (0.25 to 4.0 metres), not annotated vehicle
membership. Ground channels use HAG below 0.30 metres. Label-based segmentation
masks are saved as separate supervision, not concatenated into `channels` by
`save_bev_npz`. This supports label-independent features in the current generator,
but does not prove every historical cached raster was built with this revision.

Pending: rebuild selected rasters from raw points and compare channels; verify
inference consumes only those channels; trace fitted normalization sample IDs.
The stored normalization JSON has no fitting manifest, so independence cannot
be established from that JSON alone. No scene-to-frame mapping was found in the
upstream ImageSets lists or label text; numeric frame IDs must not be treated
as scene IDs. Scene-grouped internal validation remains unverified.

## Raw-label result

Same frozen predictions, no repairs or recalibration, original text GT:
mAP 0.7048298611; mATE 0.0589051483; mASE 0.1996224650;
mAOE 0.5453854880 rad (31.2483 degrees); NDS 0.7184294137.
These differ materially from canonicalized-GT quality metrics. Against the
paper table the numerical positions are mAP first and NDS fourth (after DSVT,
VoxelNeXt and HEDNet). Full evaluator artifacts are in `raw_label_parity`.

## Sample raster reconstruction, 2026-09-13

Rebuilt train `000004` and official validation `001372` directly from XYZ in
the raw point archives, with historical CSF ground masks whose XYZ SHA256 and
point count match the raw input. For both strips all 18 stored channels match
exactly (not merely within a tolerance); raster shape and origin also match.
No labels or segmentation masks are opened by the audit script.

Evidence: `paper_audit_v1/raster_rebuild.json`, including raw member, tile and
ground-mask hashes, ground parameters and per-channel error statistics.
Reproduction: `python -m scripts.bev.audit_wisar_raster_rebuild --raw-dir ...
--ground-cache ... --tiles ... --out <new-report.json>`.

Scope: two sampled strips, not all 2633. CSF itself was not rerun; its cached
output was verified against input hashes, not independently regenerated.
Therefore this supports label-independent feature reconstruction on the sampled
strips, not a blanket proof of all historical data lineage. Normalization fitting
provenance and internal scene separation remain unresolved.

## Normalization provenance recovered from v7

Although the exported normalization JSON lacks provenance, the retained v7
checkpoint contains `stat_tiles=64`, `norm_stats_max_tiles=64`, no external
`norm_stats` path, and an ordered `train_tiles` manifest. Current computation
uses the first 64 training tiles. The v7 and boundary train/validation sets
are identical (1166/206); neither includes the official validation partition.
An independent recomputation is provided by
`scripts.bev.audit_wisar_normalization`, with file hashes and exact comparisons
to both the parent checkpoint and the exported normalization config.
Completed result: all 64 fitting tiles belong to training; no validation overlap;
recomputed clip_min/clip_max match both parent and exported config exactly
(maximum absolute difference 0.0). Evidence:
`paper_audit_v1/normalization_recomputed.json`. Normalization fitting provenance
is now verified for this reference; earlier pending statements are superseded.

Internal splitting uses `stratified_train_val_split`: shuffle within source,
then a 15% holdout, without scene grouping. Consequently internal frame
disjointness is verified but scene independence is not established. This is
distinct from the authors' official scene-separated benchmark partition.
