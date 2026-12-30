# %%
import numpy as np
import pandas as pd
import unittest
import tempfile
import warnings

from deepsensor.data.processor import DataProcessor
from tests.utils import (
    gen_random_data_xr,
    gen_random_data_pandas,
    assert_allclose_pd,
    assert_allclose_xr,
)


def _gen_data_xr(coords=None, dims=None, data_vars=None):
    """Gen random raw data"""
    if coords is None:
        coords = dict(
            time=pd.date_range("2020-01-01", "2020-01-31", freq="D"),
            lat=np.linspace(20, 40, 30),
            lon=np.linspace(40, 60, 20),
        )
    da = gen_random_data_xr(coords, dims, data_vars)
    return da


def _gen_data_pandas(coords=None, dims=None, cols=None):
    """Gen random raw data"""
    if coords is None:
        coords = dict(
            time=pd.date_range("2020-01-01", "2020-01-31", freq="D"),
            lat=np.linspace(20, 40, 10),
            lon=np.linspace(40, 60, 10),
        )
    df = gen_random_data_pandas(coords, dims, cols)
    return df


class TestDataProcessor(unittest.TestCase):
    """Test DataProcessor

    Tests TODO:
    - Test different time frequencies
    - ...
    """

    def test_only_passing_one_x_mapping_raises_valueerror(self):
        with self.assertRaises(ValueError):
            DataProcessor(x1_map=(20, 40), x2_map=None)

    def test_unnorm_restores_data_for_each_method(self):
        """Check that the unnormalisation restores the original data for each normalisation method."""
        da_raw = _gen_data_xr()
        df_raw = _gen_data_pandas()

        dp_with_x_mappings = DataProcessor(
            time_name="time", x1_name="lat", x2_name="lon"
        )
        dp_inferred_x_mappings = DataProcessor(
            time_name="time", x1_name="lat", x2_name="lon"
        )
        dps = [dp_with_x_mappings, dp_inferred_x_mappings]

        for dp in dps:
            for method in dp.valid_methods:
                da_norm, df_norm = dp([da_raw, df_raw], method=method)
                da_unnorm, df_unnorm = dp.unnormalise([da_norm, df_norm])
                self.assertTrue(
                    assert_allclose_xr(da_unnorm, da_raw),
                    f"Original {type(da_raw).__name__} not restored for method {method}.",
                )
                self.assertTrue(
                    assert_allclose_pd(df_unnorm, df_raw),
                    f"Original {type(df_raw).__name__} not restored for method {method}.",
                )

    def test_different_names_xr(self):
        """The time, x1 and x2 dimensions can have arbitrary names and these should be restored
        after unnormalisation.
        """
        da_raw = _gen_data_xr()
        da_raw = da_raw.rename(
            {"time": "datetime", "lat": "latitude", "lon": "longitude"}
        )

        dp = DataProcessor(
            time_name="datetime", x1_name="latitude", x2_name="longitude"
        )
        da_norm = dp(da_raw)
        self.assertListEqual(
            ["time", "x1", "x2"], list(da_norm.dims), "Failed to rename dims."
        )

        da_unnorm = dp.unnormalise(da_norm)
        self.assertTrue(
            assert_allclose_xr(da_unnorm, da_raw),
            f"Original {type(da_raw).__name__} not restored.",
        )

    def test_same_names_xr(self):
        """Test edge case when dim names are already in standard form.
        """
        da_raw = _gen_data_xr()
        da_raw = da_raw.rename({"lat": "x1", "lon": "x2"})

        dp = DataProcessor()
        da_norm = dp(da_raw)
        self.assertListEqual(
            ["time", "x1", "x2"], list(da_norm.dims), "Failed to rename dims."
        )

        da_unnorm = dp.unnormalise(da_norm)
        self.assertTrue(
            assert_allclose_xr(da_unnorm, da_raw),
            f"Original {type(da_raw).__name__} not restored.",
        )

    def test_wrong_order_xr_ds(self):
        """Order of dimensions in xarray must be: time, x1, x2"""
        ds_raw = _gen_data_xr(dims=("time", "lat", "lon"), data_vars=["var1", "var2"])
        ds_raw = ds_raw.transpose("time", "lon", "lat")  # Transpose, changing order

        dp = DataProcessor(time_name="time", x1_name="lat", x2_name="lon")
        with self.assertRaises(ValueError):
            dp(ds_raw)

    def test_wrong_order_xr_da(self):
        """Order of dimensions in xarray must be: time, x1, x2"""
        da_raw = _gen_data_xr()
        da_raw = da_raw.T  # Transpose, changing order

        dp = DataProcessor(time_name="time", x1_name="lat", x2_name="lon")
        with self.assertRaises(ValueError):
            dp(da_raw)

    def test_not_passing_method_raises_valuerror(self):
        """Must pass a valid method when normalising."""
        da_raw = _gen_data_xr()
        dp = DataProcessor()
        with self.assertRaises(ValueError):
            dp(da_raw, method="not_a_valid_method")

    def test_different_names_pandas(self):
        """The time, x1 and x2 dimensions can have arbitrary names and these should be restored
        after unnormalisation.
        """
        df_raw = _gen_data_pandas()
        df_raw.index.names = ["datetime", "lat", "lon"]

        dp = DataProcessor(time_name="datetime", x1_name="lat", x2_name="lon")

        df_norm = dp(df_raw)

        self.assertListEqual(["time", "x1", "x2"], list(df_norm.index.names))

        df_unnorm = dp.unnormalise(df_norm)

        self.assertTrue(
            assert_allclose_pd(df_unnorm, df_raw),
            f"Original {type(df_raw).__name__} not restored.",
        )

    def test_same_names_pandas(self):
        """Test edge case when dim names are already in standard form.
        """
        df_raw = _gen_data_pandas()
        df_raw.index.names = ["time", "x1", "x2"]

        dp = DataProcessor()  # No name changes

        df_norm = dp(df_raw)

        self.assertListEqual(["time", "x1", "x2"], list(df_norm.index.names))

        df_unnorm = dp.unnormalise(df_norm)

        self.assertTrue(
            assert_allclose_pd(df_unnorm, df_raw),
            f"Original {type(df_raw).__name__} not restored.",
        )

    def test_wrong_order_pandas(self):
        """Order of dimensions in pandas index must be: time, x1, x2"""
        df_raw = _gen_data_pandas()
        df_raw = df_raw.swaplevel(0, 2)

        dp = DataProcessor(time_name="time", x1_name="lat", x2_name="lon")

        with self.assertRaises(ValueError):
            dp(df_raw)

    def test_extra_indexes_preserved_pandas(self):
        """Other metadata indexes are allowed (only *after* the default dimension indexes of
        [time, x1, x2] or just [x1, x2]), and these should be preserved during normalisation.
        """
        coords = dict(
            time=pd.date_range("2020-01-01", "2020-01-31", freq="D"),
            lat=np.linspace(20, 40, 30),
            lon=np.linspace(40, 60, 20),
            station=["A", "B"],
        )
        df_raw = _gen_data_pandas(coords=coords)

        dp = DataProcessor(time_name="time", x1_name="lat", x2_name="lon")

        df_norm = dp(df_raw)
        df_unnorm = dp.unnormalise(df_norm)

        self.assertListEqual(list(df_raw.index.names), list(df_unnorm.index.names))
        self.assertTrue(
            assert_allclose_pd(df_unnorm, df_raw),
            f"Original {type(df_raw).__name__} not restored.",
        )

    def test_wrong_extra_indexes_pandas(self):
        """Other metadata indexes are allowed but if they are not *after* the default dimension
        indexes of [time, x1, x2] or just [x1, x2], then an error should be raised.
        """
        coords = dict(
            station=["A", "B"],
            time=pd.date_range("2020-01-01", "2020-01-31", freq="D"),
            lat=np.linspace(20, 40, 30),
            lon=np.linspace(40, 60, 20),
        )
        df_raw = _gen_data_pandas(coords=coords)

        dp = DataProcessor(time_name="time", x1_name="lat", x2_name="lon")

        with self.assertRaises(ValueError):
            dp(df_raw)

    def test_saving_and_loading(self):
        """Test saving and loading DataProcessor"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            da_raw = _gen_data_xr()
            df_raw = _gen_data_pandas()

            dp = DataProcessor(time_name="time", x1_name="lat", x2_name="lon")
            # Normalise some data to store normalisation parameters in config
            da_norm = dp(da_raw, method="mean_std")
            df_norm = dp(df_raw, method="min_max")

            dp.save(tmp_dir)

            dp_loaded = DataProcessor(tmp_dir)

            # Check that the TaskLoader was saved and loaded correctly
            self.assertEqual(
                dp.config,
                dp_loaded.config,
                "Config not saved and loaded correctly",
            )

    def test_validate_coord_mappings_different_ranges_warns(self):
        """Different coordinate ranges should emit a UserWarning without NumPy scalar errors."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dp = DataProcessor(x1_map=(0, 10), x2_map=(0, 20))

        self.assertEqual(dp.x1_map, (0.0, 10.0))
        self.assertEqual(dp.x2_map, (0.0, 20.0))
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        self.assertEqual(len(user_warnings), 1)
        msg = str(user_warnings[0].message)
        self.assertIn("10.0", msg)
        self.assertIn("20.0", msg)

    def test_validate_coord_mappings_floating_point_noise_no_warning(self):
        """Floating-point rounding noise between equal ranges must not trigger a warning."""
        # Reproduces (min + range) - min floating-point rounding drift (~1.4e-14)
        x1_map = (41.3, 41.3 + 8.4)
        x2_map = (-92.1, -92.1 + 8.4)
        self.assertNotEqual(x1_map[1] - x1_map[0], x2_map[1] - x2_map[0])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dp = DataProcessor(x1_map=x1_map, x2_map=x2_map)

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        self.assertEqual(user_warnings, [])
        self.assertEqual(dp.x1_map, x1_map)
        self.assertEqual(dp.x2_map, x2_map)

    def test_inferred_coord_mappings_with_fp_drift_no_warning(self):
        """Inferring coord mappings on float64/float32 grids with fp drift must not crash or warn."""
        for dtype in (np.float64, np.float32):
            coords = dict(
                time=pd.date_range("2020-01-01", "2020-01-03", freq="D"),
                lat=np.linspace(41.3, 49.7, 10, dtype=dtype),
                lon=np.linspace(-92.1, -83.7, 10, dtype=dtype),
            )
            da_raw = _gen_data_xr(coords=coords)
            dp = DataProcessor(time_name="time", x1_name="lat", x2_name="lon")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                dp(da_raw)
            user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
            self.assertEqual(user_warnings, [])

    def test_validate_coord_mappings_small_scale_and_orientation(self):
        """Small-scale stretching and opposite axis signs should warn; equal descending should not."""
        # Small-scale stretching (5x difference at 1e-9 scale) must still warn
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            DataProcessor(x1_map=(0.0, 1e-9), x2_map=(0.0, 5e-9))
        self.assertEqual(
            len([w for w in caught if issubclass(w.category, UserWarning)]), 1
        )

        # Opposite orientation (-20 vs +20) warns symmetrically
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            DataProcessor(x1_map=(40.0, 20.0), x2_map=(40.0, 60.0))
        self.assertEqual(
            len([w for w in caught if issubclass(w.category, UserWarning)]), 1
        )

        # Matching descending ranges (-20 and -20) do not warn
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            DataProcessor(x1_map=(40.0, 20.0), x2_map=(60.0, 40.0))
        self.assertEqual([w for w in caught if issubclass(w.category, UserWarning)], [])

    def test_validate_coord_mappings_invalid_inputs_raise(self):
        """Invalid lengths, types, zero ranges, and non-finite bounds should raise."""
        # Valid 1D numpy arrays of length 2 are coerced to float 2-tuples
        dp = DataProcessor(x1_map=np.array([4.1, 4.2]), x2_map=np.array([10.1, 10.2]))
        self.assertEqual(dp.x1_map, (4.1, 4.2))
        self.assertEqual(dp.x2_map, (10.1, 10.2))
        self.assertIsInstance(dp.x1_map, tuple)

        for bad_x1, bad_x2 in [
            ((1.0,), (0.0, 1.0)),
            ((0.0, 1.0, 2.0), (0.0, 1.0)),
            ((0.0, 1.0), (0.0, 1.0, 2.0)),
            ("12", (0.0, 1.0)),
            ((0.0, 1.0), b"12"),
            (("a", "b"), (0.0, 1.0)),
            (np.zeros((2, 2)), (0.0, 1.0)),
        ]:
            with self.assertRaises(TypeError):
                DataProcessor(x1_map=bad_x1, x2_map=bad_x2)

        for bad_x1, bad_x2 in [
            ((5.0, 5.0), (0.0, 1.0)),
            ((0.0, 1.0), (5.0, 5.0)),
            ((np.nan, 1.0), (0.0, 1.0)),
            ((0.0, np.inf), (0.0, 1.0)),
            ((-1e308, 1e308), (0.0, 1.0)),
        ]:
            with self.assertRaises(ValueError):
                DataProcessor(x1_map=bad_x1, x2_map=bad_x2)


if __name__ == "__main__":
    unittest.main()
