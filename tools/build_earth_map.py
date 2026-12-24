"""Draw the Earth texture of the dashboard from Natural Earth (public domain).

    pip install -r tools/requirements.txt
    python tools/build_earth_map.py

Equirectangular, longitude -180 at the left edge. Red is land, green is populated places,
blue is ice. Writes earth-4096.webp and earth-2048.webp to dashboard/public/assets.
"""
import io
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor

import shapefile
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from fetch_storms import OUTPUT, download

SOURCE = "https://naciscdn.org/naturalearth/50m/"
LAYERS = {
    "land": "physical/ne_50m_land",
    "lakes": "physical/ne_50m_lakes",
    "glaciers": "physical/ne_50m_glaciated_areas",
    "shelves": "physical/ne_50m_antarctic_ice_shelves_polys",
    "places": "cultural/ne_50m_populated_places_simple",
}
WIDTH, HEIGHT = 8192, 4096  # drawn at twice the largest output size
ASSETS = OUTPUT.parent / "assets"


def read(name):
    path = LAYERS[name]
    archive = zipfile.ZipFile(io.BytesIO(download(f"{SOURCE}{path}.zip")))
    parts = {kind: io.BytesIO(archive.read(f"{path.split('/')[1]}.{kind}")) for kind in ("shp", "shx", "dbf")}
    return shapefile.Reader(**parts)


def pixel(longitude, latitude):
    return (longitude + 180) / 360 * WIDTH, (90 - latitude) / 180 * HEIGHT


def fill(draw, layer, inside, outside):
    for shape in layer.shapes():
        geometry = shape.__geo_interface__
        polygons = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            polygons = [polygons]
        for outline, *holes in polygons:
            draw.polygon([pixel(*point[:2]) for point in outline], fill=inside)
            for hole in holes:
                draw.polygon([pixel(*point[:2]) for point in hole], fill=outside)


def main():
    with ThreadPoolExecutor(len(LAYERS)) as pool:
        layers = dict(zip(LAYERS, pool.map(read, LAYERS)))

    land, ice, light = (Image.new("L", (WIDTH, HEIGHT)) for _ in range(3))
    fill(ImageDraw.Draw(land), layers["land"], 255, 0)
    fill(ImageDraw.Draw(land), layers["lakes"], 0, 255)
    fill(ImageDraw.Draw(ice), layers["glaciers"], 255, 0)
    fill(ImageDraw.Draw(ice), layers["shelves"], 255, 0)

    draw = ImageDraw.Draw(light)
    places = [record.as_dict() for record in layers["places"].records()]
    for place in sorted(places, key=lambda place: place["pop_max"]):
        if place["pop_max"] < 50_000:
            continue
        size = math.log10(place["pop_max"] / 50_000)  # 0 to about 2.8
        x, y = pixel(place["longitude"], place["latitude"])
        radius = 1.5 + 2.4 * size
        stretch = 1 / max(.2, math.cos(math.radians(place["latitude"])))  # round on the globe
        draw.ellipse((x - radius * stretch, y - radius, x + radius * stretch, y + radius),
                     fill=round(95 + 55 * size))
    light = ImageChops.lighter(light.filter(ImageFilter.GaussianBlur(2)),
                               light.filter(ImageFilter.GaussianBlur(7)))

    picture = Image.merge("RGB", (land, light, ice))
    ASSETS.mkdir(parents=True, exist_ok=True)
    for width in (4096, 2048):
        path = ASSETS / f"earth-{width}.webp"
        picture.resize((width, width // 2), Image.Resampling.LANCZOS).save(path, quality=82, method=6)
        print(path.name, f"{path.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
