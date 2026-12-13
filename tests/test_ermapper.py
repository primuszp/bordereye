"""ERS read/write correctness: georeferencing, nodata, byte order, dtypes.

The georeferencing assertions encode the GDAL/ER Mapper convention:
RegistrationCoord is the world coordinate of the TOP-LEFT CORNER of the
registration cell (RegistrationCellX/Y). These tests were cross-validated
against GDAL's ERS driver (rasterio) — do not change the expected numbers
without re-checking interoperability.
"""
import numpy as np
import pytest

from bordereye import ERMapper, RasterGrid

DATA = np.array([[0.0, 1.5, np.nan], [2.0, 0.0, 3.25]], dtype=np.float64)


def _write_header(path, *, byteorder="LSBFirst", reg_cell=(0, 0),
                  reg_coord=(650000.0, 240001.0), celltype="IEEE4ByteReal",
                  nullcell="-99999.0"):
    lines = [
        "DatasetHeader Begin",
        '\tVersion = "6.4"',
        "\tDatasetType = ERStorage",
        "\tDataType = Raster",
        f"\tByteOrder = {byteorder}",
        "\tRasterInfo Begin",
        f"\t\tCellType = {celltype}",
    ]
    if nullcell is not None:
        lines.append(f"\t\tNullCellValue = {nullcell}")
    lines += [
        f"\t\tRegistrationCellX = {reg_cell[0]}",
        f"\t\tRegistrationCellY = {reg_cell[1]}",
        "\t\tCellInfo Begin",
        "\t\t\tXDimension = 0.5",
        "\t\t\tYDimension = 0.5",
        "\t\tCellInfo End",
        "\t\tNrOfLines = 2",
        "\t\tNrOfCellsPerLine = 3",
        "\t\tRegistrationCoord Begin",
        f"\t\t\tEastings = {reg_coord[0]}",
        f"\t\t\tNorthings = {reg_coord[1]}",
        "\t\tRegistrationCoord End",
        "\t\tNrOfBands = 1",
        "\tRasterInfo End",
        "DatasetHeader End",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_roundtrip_exact(tmp_path):
    r = RasterGrid.from_dense(DATA, cell_size=0.5, origin=(650000.0, 240000.0))
    em = ERMapper()
    em.write(tmp_path / "rt.ers", r)
    back = em.read(tmp_path / "rt.ers")
    assert back.bounds == r.bounds
    assert np.allclose(back.cell_size, r.cell_size)
    assert np.allclose(back.mean, DATA, equal_nan=True)


def test_zero_is_not_nodata(tmp_path):
    """Regression: legitimate 0.0 cells must survive the roundtrip."""
    r = RasterGrid.from_dense(DATA, cell_size=0.5, origin=(0.0, 0.0))
    em = ERMapper()
    em.write(tmp_path / "z.ers", r)
    back = em.read(tmp_path / "z.ers")
    assert (np.nan_to_num(back.mean, nan=-1) == 0).sum() == 2


def test_corner_registration_convention(tmp_path):
    """RegistrationCoord is the top-left CORNER of cell (0,0), not its centre."""
    _write_header(tmp_path / "c.ers")
    np.where(np.isnan(DATA), -99999, DATA).astype("<f4").tofile(tmp_path / "c")
    back = ERMapper().read(tmp_path / "c.ers")
    # 3x2 cells of 0.5 m, top-left corner (650000, 240001)
    assert back.bounds == (650000.0, 240000.0, 650001.5, 240001.0)


def test_nonzero_registration_cell(tmp_path):
    """RegistrationCellX/Y shift the grid like GDAL's ERS driver."""
    _write_header(tmp_path / "rc.ers", reg_cell=(2, 1), reg_coord=(650001.0, 240000.5))
    np.where(np.isnan(DATA), -99999, DATA).astype("<f4").tofile(tmp_path / "rc")
    back = ERMapper().read(tmp_path / "rc.ers")
    assert back.bounds == (650000.0, 240000.0, 650001.5, 240001.0)


def test_msb_byte_order(tmp_path):
    _write_header(tmp_path / "m.ers", byteorder="MSBFirst")
    np.where(np.isnan(DATA), -99999, DATA).astype(">f4").tofile(tmp_path / "m")
    back = ERMapper().read(tmp_path / "m.ers")
    assert np.allclose(back.mean, DATA, equal_nan=True)


def test_missing_nullcellvalue_keeps_zeros(tmp_path):
    _write_header(tmp_path / "n.ers", nullcell=None)
    np.nan_to_num(DATA, nan=7.0).astype("<f4").tofile(tmp_path / "n")
    back = ERMapper().read(tmp_path / "n.ers")
    assert not np.isnan(back.mean).any()
    assert (back.mean == 0).sum() == 2


def test_unknown_celltype_raises(tmp_path):
    _write_header(tmp_path / "u.ers", celltype="IEEE16ByteReal")
    DATA.astype("<f4").tofile(tmp_path / "u")
    with pytest.raises(ValueError, match="CellType"):
        ERMapper().read(tmp_path / "u.ers")


def test_size_mismatch_raises(tmp_path):
    _write_header(tmp_path / "s.ers")
    np.zeros(5, dtype="<f4").tofile(tmp_path / "s")  # header says 6 cells
    with pytest.raises(ValueError, match="size mismatch"):
        ERMapper().read(tmp_path / "s.ers")


def test_integer_celltype_roundtrip(tmp_path):
    r = RasterGrid.from_dense(
        np.array([[1.0, 2.0], [np.nan, 40000.0]]), cell_size=1.0, origin=(0.0, 0.0)
    )
    em = ERMapper()
    em.write(tmp_path / "i.ers", r, celltype="Unsigned16BitInteger", nodata=65535)
    back = em.read(tmp_path / "i.ers")
    assert np.allclose(back.mean, [[1, 2], [np.nan, 40000]], equal_nan=True)


def test_integer_celltype_rejects_unrepresentable_default_nodata(tmp_path):
    raster = RasterGrid.from_dense(
        np.array([[1.0, np.nan]]), cell_size=1.0, origin=(0.0, 0.0)
    )

    with pytest.raises(ValueError, match="nodata must be an integer"):
        ERMapper().write(tmp_path / "bad.ers", raster, celltype="Unsigned8BitInteger")


def test_integer_celltype_rejects_fractional_or_out_of_range_values(tmp_path):
    fractional = RasterGrid.from_dense(
        np.array([[1.5]]), cell_size=1.0, origin=(0.0, 0.0)
    )
    too_large = RasterGrid.from_dense(
        np.array([[256.0]]), cell_size=1.0, origin=(0.0, 0.0)
    )

    with pytest.raises(ValueError, match="raster values must be integers"):
        ERMapper().write(tmp_path / "fractional.ers", fractional, celltype="Unsigned8BitInteger", nodata=255)
    with pytest.raises(ValueError, match="raster values must be integers"):
        ERMapper().write(tmp_path / "large.ers", too_large, celltype="Unsigned8BitInteger", nodata=255)


def test_nan_nodata_header_masks_nan_values(tmp_path):
    _write_header(tmp_path / "nan.ers", nullcell="nan")
    DATA.astype("<f4").tofile(tmp_path / "nan")

    back = ERMapper().read(tmp_path / "nan.ers")

    assert np.allclose(back.mean, DATA, equal_nan=True)


def test_header_text_rejects_injection_characters(tmp_path):
    raster = RasterGrid.from_dense(DATA, cell_size=1.0, origin=(0.0, 0.0))
    with pytest.raises(ValueError, match="quotes or newlines"):
        ERMapper().write(tmp_path / "bad.ers", raster, projection='EOV"\nDatasetHeader End')
