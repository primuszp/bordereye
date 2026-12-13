"""Scan huge LAS/LAZ collections quickly by reading headers only."""
from pathlib import Path

from bordereye import export_tile_layout_csv, plot_tile_layout, scan_tiles, summarize_tiles

tiles = scan_tiles(Path("data/tiles"), recursive=True)
print(summarize_tiles(tiles))
export_tile_layout_csv(tiles, "output/tile_layout.csv")
if tiles:
    plot_tile_layout(tiles, "output/tile_layout.png")
