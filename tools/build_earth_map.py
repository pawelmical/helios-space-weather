"""Build the Earth textures of the dashboard from NASA maps.

    pip install -r tools/requirements.txt
    python tools/build_earth_map.py

Equirectangular, longitude -180 at the left edge. Writes day, night and clouds in three
widths to dashboard/public/assets.

- Day: Blue Marble Next Generation with topography and bathymetry, December 2004
- Night: Black Marble 2016, city lights in grey
- Clouds: NASA/GSFC Scientific Visualization Studio, animation 3615. NASA publishes the same
  map with and without clouds. The cover is worked out from the two: with clouds = cover +
  (1 - cover) * without. The map without clouds has only 2048 px. Along a coast the blurred
  sea or land then differs from the sharp one, but never towards white in all three colours,
  so the smallest of the three answers leaves no outline.
"""
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageFilter

from fetch_storms import OUTPUT, download

IMAGES = "https://assets.science.nasa.gov/content/dam/science/"
SOURCES = {
    "day": "esd/eo/images/bmng/bmng-topography-bathymetry/december/world.topo.bathy.200412.3x5400x2700.jpg",
    "night": "esd/eo/images/imagerecords/144000/144897/BlackMarble_2016_3km_gray.jpg",
    "cloudy": "cds/svs/a000000/a003600/a003615/flat_earth_Largest_still-0330.tif",
    "clear": "cds/svs/a000000/a003600/a003615/earth_noClouds-0330.tif",
}
# Smallest first for a quick start, then one of the others: 2048 for small screens.
WIDTHS = {1024: {"day": 62, "night": 60, "clouds": 55}, 2048: {"day": 66, "night": 60, "clouds": 52}, 4096: {"day": 70, "night": 62, "clouds": 50}}
ASSETS = OUTPUT.parent / "assets"
Image.MAX_IMAGE_PIXELS = None


def read(name):
    return Image.open(io.BytesIO(download(IMAGES + SOURCES[name])))


def sized(picture, width):
    return picture.resize((width, width // 2), Image.Resampling.LANCZOS)


def cloud_cover(cloudy, clear, width=4096):
    with_clouds, without = (np.asarray(sized(picture.convert("RGB"), width), dtype=np.float32) / 255
                            for picture in (cloudy, clear))
    cover = ((with_clouds - without) / np.maximum(1 - without, .08)).min(axis=2)
    # A thin, even veil is mostly cold ground that the source takes for cloud, as in Australia. Over the
    # high Andes that ground is as bright as real cloud, so it stays.
    cover = np.clip((cover - .42) / .46, 0, 1)
    # The source has no clouds near the poles. Let them end softly.
    latitude = np.abs(90 - (np.arange(width // 2) + .5) / (width // 2) * 180)
    cover *= np.clip((63 - latitude) / 9, 0, 1)[:, None]
    return Image.fromarray(np.uint8(cover * 255)).filter(ImageFilter.MedianFilter(3))


def main():
    with ThreadPoolExecutor(len(SOURCES)) as pool:
        maps = dict(zip(SOURCES, pool.map(read, SOURCES)))
    layers = {
        "day": maps["day"].convert("RGB"),
        "night": maps["night"].convert("L"),
        "clouds": cloud_cover(maps["cloudy"], maps["clear"]),
    }
    ASSETS.mkdir(parents=True, exist_ok=True)
    for width, qualities in WIDTHS.items():
        for name, quality in qualities.items():
            path = ASSETS / f"earth-{name}-{width}.webp"
            sized(layers[name], width).save(path, quality=quality, method=6)
            print(path.name, f"{path.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
