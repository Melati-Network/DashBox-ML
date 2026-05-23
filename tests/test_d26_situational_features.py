import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import json

from dashbox_ml.features.factory import FeatureFactory


class TestD26SituationalFeatures(unittest.TestCase):
    """Unit tests for D26: Situational Awareness and Diurnal Feature Expansion."""

    def setUp(self):
        self.factory = FeatureFactory()

    def _get_base_df(self, timestamps=None, bins=None, city="london") -> pd.DataFrame:
        """Helper to build a robust dummy DataFrame for testing."""
        if timestamps is None:
            timestamps = [pd.Timestamp("2026-05-23 12:00:00+00:00")]
        if bins is None:
            bins = [15.0]

        n_rows = len(timestamps) * len(bins)
        
        # Cross product of timestamps and bins
        ts_list = []
        bin_list = []
        for ts in timestamps:
            for b in bins:
                ts_list.append(ts)
                bin_list.append(b)

        return pd.DataFrame({
            "city": [city] * n_rows,
            "bin": bin_list,
            "timestamp": ts_list,
            "best_bid": [0.50] * n_rows,
            "best_ask": [0.52] * n_rows,
            "bid_depth": [100.0] * n_rows,
            "ask_depth": [100.0] * n_rows,
            "total_bins": [len(bins)] * n_rows,
            "hours_to_resolve": [24.0] * n_rows,
            "days_to_resolve": [1.0] * n_rows,
            "market_type": ["high"] * n_rows,
            "target_date": [pd.Timestamp("2026-05-23 17:00:00+00:00")] * n_rows,
            "obs_temp": [20.0] * n_rows,
            "obs_apparent_temp_c": [19.0] * n_rows,
            "obs_cloudcover": [10.0] * n_rows,
            "obs_radiation": [600.0] * n_rows,
            "obs_wind_kph": [10.0] * n_rows,
            "obs_lag_minutes": [15.0] * n_rows,
            "obs_pressure": [1013.25] * n_rows,
            "obs_humidity": [60.0] * n_rows,
            "obs_valid_time": [ts_list[0]] * n_rows,
            "fc_ecmwf_peak": [21.0] * n_rows,
            "fc_gfs_peak": [20.5] * n_rows,
            "fc_icon_peak": [20.8] * n_rows,
            "fc_age_hours": [6.0] * n_rows,
        })

    def test_solar_elevation_angle(self):
        """Verify that solar_elevation_angle peaks at local noon and is negative at night."""
        # Using London coordinate (lat: 51.5074, lon: -0.1278)
        # 12:00 UTC (noon) in May in London should have a high solar elevation angle
        df_noon = self._get_base_df(timestamps=[pd.Timestamp("2026-05-23 12:00:00+00:00")])
        res_noon = self.factory.transform(df_noon)
        solar_noon = res_noon["solar_elevation_angle"].iloc[0]
        
        # 00:00 UTC (midnight) in London should have a negative solar elevation angle
        df_night = self._get_base_df(timestamps=[pd.Timestamp("2026-05-23 00:00:00+00:00")])
        res_night = self.factory.transform(df_night)
        solar_night = res_night["solar_elevation_angle"].iloc[0]

        self.assertGreater(solar_noon, 0, "Noon solar elevation should be positive.")
        self.assertLess(solar_night, 0, "Midnight solar elevation should be negative.")
        self.assertGreater(solar_noon, solar_night, "Noon solar elevation should be greater than midnight.")

    def test_dew_point_depression(self):
        """Verify that dew_point_depression behaves logically according to relative humidity."""
        # High relative humidity (e.g. 95%) -> dew point depression close to 0
        df_wet = self._get_base_df()
        df_wet["obs_humidity"] = 95.0
        res_wet = self.factory.transform(df_wet)
        dep_wet = res_wet["dew_point_depression"].iloc[0]

        # Dry relative humidity (e.g. 20%) -> high dew point depression
        df_dry = self._get_base_df()
        df_dry["obs_humidity"] = 20.0
        res_dry = self.factory.transform(df_dry)
        dep_dry = res_dry["dew_point_depression"].iloc[0]

        self.assertGreaterEqual(dep_wet, 0.0)
        self.assertGreater(dep_dry, dep_wet, "Dry air should have a higher dew point depression than wet air.")
        self.assertGreater(dep_dry, 10.0, "Dry air (20% RH, 20C) should have depression > 10C.")

    def test_market_implied_entropy(self):
        """Verify market implied entropy behavior under different mid price spreads."""
        # Entropy should be minimal (near 0) if one bin has most of the mid_price weight
        # and peaks when the weight is evenly distributed.
        
        # Evenly spread mid prices across 5 bins (entropy should be high)
        df_even = self._get_base_df(bins=[10.0, 11.0, 12.0, 13.0, 14.0])
        res_even = self.factory.transform(df_even)
        entropy_even = res_even["market_implied_entropy"].iloc[0]

        # Concentrated mid prices: one bin is high, others are very low
        df_conc = self._get_base_df(bins=[10.0, 11.0, 12.0, 13.0, 14.0])
        # Modify mid price values implicitly via best_bid / best_ask
        # For even, bid/ask are 0.50/0.52 so mid is 0.51 for all bins.
        # Let's make concentrated: bin 10.0 is very high (e.g. 0.99), others very low (0.01)
        bids = [0.98 if b == 10.0 else 0.005 for b in df_conc["bin"]]
        asks = [1.00 if b == 10.0 else 0.015 for b in df_conc["bin"]]
        df_conc["best_bid"] = bids
        df_conc["best_ask"] = asks
        
        res_conc = self.factory.transform(df_conc)
        entropy_conc = res_conc["market_implied_entropy"].iloc[0]

        # Max Shannon entropy for 5 states is log2(5) = ~2.32
        self.assertAlmostEqual(entropy_even, np.log2(5), delta=0.1, msg="Even distribution should have near maximum entropy.")
        self.assertLess(entropy_conc, 1.0, "Concentrated distribution should have low entropy.")
        self.assertGreater(entropy_even, entropy_conc, "Even spread should have higher entropy than concentrated.")

    def test_obs_valid_recency_min(self):
        """Verify that obs_valid_recency_min correctly measures the delay between timestamp and valid_time."""
        ts = pd.Timestamp("2026-05-23 12:00:00+00:00")
        
        # Test Case 1: observation is 15 minutes old
        df1 = self._get_base_df(timestamps=[ts])
        df1["obs_valid_time"] = ts - pd.Timedelta(minutes=15)
        res1 = self.factory.transform(df1)
        self.assertAlmostEqual(res1["obs_valid_recency_min"].iloc[0], 15.0)

        # Test Case 2: observation is exactly current (0 min delay)
        df2 = self._get_base_df(timestamps=[ts])
        df2["obs_valid_time"] = ts
        res2 = self.factory.transform(df2)
        self.assertAlmostEqual(res2["obs_valid_recency_min"].iloc[0], 0.0)

    def test_climatology_zscore(self):
        """Verify climatology z-score behaves correctly and handles missing profiles gracefully."""
        # London in May (month 5). Climatology configuration should have standard stats for london.
        # Let's verify with historical london climatology if available
        df_london = self._get_base_df(city="london", timestamps=[pd.Timestamp("2026-05-23 12:00:00+00:00")])
        df_london["obs_temp"] = 15.0 # Let's say observed temperature is 15.0
        res_london = self.factory.transform(df_london)
        z_london = res_london["climatology_zscore"].iloc[0]
        
        self.assertTrue(not np.isnan(z_london), "Z-score for london should not be NaN")
        
        # Missing profile (unknown city) should fallback gracefully to NaN
        df_unknown = self._get_base_df(city="unknown-city-xyz")
        res_unknown = self.factory.transform(df_unknown)
        z_unknown = res_unknown["climatology_zscore"].iloc[0]
        self.assertTrue(np.isnan(z_unknown), "Unknown city Z-score should be NaN")

    def test_rolling_aggregations(self):
        """Verify rolling calculations for pressure_trend_3h, fc_revision_momentum, and heat_accumulation_6h."""
        # Create a series of hourly snapshots spanning 13 hours (from 00:00 to 12:00)
        timestamps = [
            pd.Timestamp("2026-05-23 00:00:00+00:00") + pd.Timedelta(hours=i)
            for i in range(13)
        ]
        
        df = self._get_base_df(timestamps=timestamps)
        
        # Set pressure values to have a clear trend
        # Pressure increases from 1010 to 1022 (+1 per hour)
        df["obs_pressure"] = [1010.0 + i for i in range(len(timestamps))]
        
        # Set forecast peaks so that we have revision momentum
        # Let's say the consensus increases from 20.0 to 26.0 (+0.5 per hour)
        df["fc_ecmwf_peak"] = [20.0 + i * 0.5 for i in range(len(timestamps))]
        df["fc_gfs_peak"] = [20.0 + i * 0.5 for i in range(len(timestamps))]
        df["fc_icon_peak"] = [20.0 + i * 0.5 for i in range(len(timestamps))]
        
        # Set temperature to test heat accumulation (degree-hours above 15)
        # Temp values starting from 14.0, increasing by 2.0 per hour:
        # [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
        df["obs_temp"] = [14.0 + i * 2.0 for i in range(len(timestamps))]
        
        res = self.factory.transform(df).sort_values("timestamp")
        
        # 1. Check pressure_trend_3h (diff over 3h)
        # At 12:00 (index 12), pressure is 1022. 3h ago searchsorted clips to 08:00 (index 8), diff is +4.
        trend_3h = res.iloc[12]["pressure_trend_3h"]
        self.assertAlmostEqual(trend_3h, 4.0)

        # 2. Check fc_revision_momentum (diff over 12h)
        # At 12:00 (index 12), fc_consensus is 26.0. 12h ago (00:00, index 0) fc_consensus was 20.0. Diff is +6.0.
        momentum = res.iloc[12]["fc_revision_momentum"]
        self.assertAlmostEqual(momentum, 6.0)

        # 3. Check heat_accumulation_6h (degree-hours sum over 6h)
        # Temp above 15: [max(0, temp - 15) for temp in obs_temp]
        # Temps: [14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0]
        # Above 15: [0.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0, 23.0]
        # At 12:00 (index 12), a 6h window (exclusive of endpoints because of rolling time-window)
        # covers 06:00 (index 6) to 12:00 (index 12).
        # The values in this 6h window are for indices [7, 8, 9, 10, 11, 12] (06:00 is exclusive on left):
        # [13.0, 15.0, 17.0, 19.0, 21.0, 23.0]
        # Sum is 13 + 15 + 17 + 19 + 21 + 23 = 108.0.
        heat_6h = res.iloc[12]["heat_accumulation_6h"]
        self.assertAlmostEqual(heat_6h, 108.0)


if __name__ == "__main__":
    unittest.main()
