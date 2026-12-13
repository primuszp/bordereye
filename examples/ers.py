import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import ERMapper
from bordereye.paths import data_file

raster = ERMapper().read(data_file("rasters/jeli_mean_z_ground.ers"))

plt.imshow(raster.mean, cmap="viridis")
plt.colorbar()
plt.title("ERS Raster")
plt.show()
