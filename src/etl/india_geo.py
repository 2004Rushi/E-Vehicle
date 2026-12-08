"""Lightweight offline India boundary GeoJSON for Altair/Vega geographic maps."""

from __future__ import annotations

from typing import Any

# Simplified India mainland & major coastal silhouette polygon ([lon, lat])
# Ensures geographic maps render crisply offline without external map tile servers.
INDIA_OUTLINE_COORDS: list[list[float]] = [
    [68.18, 23.65],
    [69.05, 22.85],
    [69.00, 22.20],
    [70.45, 20.90],
    [72.20, 21.65],
    [72.65, 21.10],
    [72.80, 19.05],
    [73.30, 17.00],
    [73.85, 15.40],
    [74.40, 14.30],
    [75.10, 12.60],
    [76.25, 9.95],
    [77.55, 8.08],
    [78.15, 8.80],
    [79.85, 10.30],
    [80.30, 13.08],
    [80.10, 15.20],
    [82.25, 16.95],
    [84.90, 19.25],
    [86.95, 20.75],
    [88.15, 21.65],
    [88.95, 22.15],
    [88.70, 24.10],
    [88.20, 26.55],
    [89.85, 26.20],
    [89.95, 25.20],
    [92.30, 25.10],
    [91.25, 23.65],
    [92.85, 22.05],
    [93.35, 23.90],
    [94.45, 24.40],
    [95.20, 26.80],
    [97.35, 28.00],
    [95.80, 29.20],
    [92.05, 27.90],
    [88.85, 27.80],
    [88.15, 27.10],
    [84.50, 27.45],
    [81.10, 28.60],
    [79.00, 31.15],
    [77.60, 32.50],
    [79.10, 34.40],
    [77.90, 35.45],
    [74.50, 36.85],
    [73.75, 34.50],
    [74.60, 32.65],
    [73.85, 30.10],
    [70.95, 27.95],
    [69.50, 26.90],
    [71.00, 24.65],
    [68.40, 24.30],
    [68.18, 23.65],
]


def get_india_outline_geojson() -> dict[str, Any]:
    """Return a GeoJSON FeatureCollection representing India's outline for Altair geoshape."""
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "India"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [INDIA_OUTLINE_COORDS],
                },
            }
        ],
    }
