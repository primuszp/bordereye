"""Generic SHP output and input with NumPy polygon arrays."""
import numpy as np

from bordereye import read_shapefile, write_shapefile

boxes = [np.array([[0, 0], [4, 0], [4, 2], [0, 2]], dtype=float)]
write_shapefile(boxes, "output/boxes.shp")
loaded = read_shapefile("output/boxes.shp")
print(loaded[0].vertices, loaded[0].properties)
