import numpy as np
import yaml
from PIL import Image


def write_map(tmp_path, pixels, name="map", resolution=.1, origin=(0., 0., 0.)):
    # Deliberately use an image name that differs from the YAML stem.
    image = tmp_path / f"{name}_occupancy.png"
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(image)
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump({"image": image.name, "resolution": resolution,
                                    "origin": list(origin)}))
    return path


def load_map(loader, path, **settings):
    return loader.load({"map_dir": str(path.parent), "map_yaml": path.name,
                        "centerline_autoload": False, "walls_autoload": False, **settings})
