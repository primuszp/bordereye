# BEV vehicle candidate verification

`bordereye.ml.bev.review_vehicle_detection` reviews an already decoded OBB.
It does not modify the model, recover missed detections, or change NMS.

```python
from bordereye.ml.bev import VehiclePostprocessConfig, review_vehicle_detection

# Select original non-ground XYZ inside this OBB, and sample its DTM.
# Do not clip the input heights to the vehicle band beforehand.
review = review_vehicle_detection(detection, obb_xyz, obb_hag)
print(review.accepted, review.reasons, review.measurements)
```

The default `VehicleGeometryLimits` allow length 1.8–24.5 m, width 1.0–3.0 m,
and model height 0.65–4.4 m. These are configurable detection tolerances. They
are not legal compliance tests. The [6/1990 KöHÉM regulation, section 5](https://net.jogtar.hu/jogszabaly?docid=99000006.koh)
generally specifies 2.55 m width (2.60 m for insulated bodies), 4.00 m height,
and different lengths for buses and vehicle combinations. Mirrors, special
vehicles, exceptions and measurement error require additional interpretation.
The lower limits are heuristics for cars/buses/trucks, not statutory limits;
this default is not intended to verify motorcycles.

The review also requires at least 30 observed non-ground points, at least 30
points in the plausible vehicle-height band, and mean OBB segmentation support
of 0.12. A low footprint covering less than 20% of the model OBB requires
segmentation support of at least 0.25. When most returns are above 4.4 m,
the low footprint must cover at least 35% and have plausible length/width,
or have segmentation support of at least 0.50. This preserves coherent low
vehicles under canopies, even with weak segmentation, while rejecting high
structures without matching low-object evidence. Thresholds are heuristic
and must be evaluated against independent labels before reporting accuracy.

Observed roof height is relative to terrain. It is not the vertical span of
the observed points: an aerial scan can sample only a vehicle's roof. Observed
XY box sizes are reported as diagnostics, since partial returns underestimate
the true vehicle extent. Reasons and measurements are returned even for rejected
candidates, so callers can preserve a full audit and original detection IDs.

The present BEV decoder clips each predicted box side at 12 m. Relaxing the
postprocessing length limit does not remove that decoder limitation or enable
accurate geometry for longer buses and combinations.

The Erdő Háza case-study runner is retained with its output artifacts. It uses
`obb_point_indices`, the existing ground DTM and all unfiltered non-ground
returns; it saves retained OBB rasters, masks restricted to retained OBBs, and
an audit CSV/JSON. Original model probability rasters remain available.
