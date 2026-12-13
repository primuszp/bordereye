"""Merge LAS/LAZ tiles without loading the complete cloud into memory."""
from bordereye import list_las_files, merge_las

files = list_las_files("data/tiles")
report = merge_las(files, "output/merged.laz")
print(f"merged {report.input_files} files / {report.total_points:,} points")
