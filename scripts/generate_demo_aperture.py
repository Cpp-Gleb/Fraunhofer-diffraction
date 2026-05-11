\
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


class DemoApertureGenerator:
    def __init__(self, size: int) -> None:
        self._size = size

    def generate(self) -> np.ndarray:
        grid_y, grid_x = np.indices((self._size, self._size), dtype=np.float64)
        center = (self._size - 1) / 2.0
        x = (grid_x - center) / center
        y = (grid_y - center) / center
        radius = np.sqrt(x ** 2 + y ** 2)
        angle = np.arctan2(y, x)

        outer_radius = 0.68
        inner_radius = 0.28
        star_radius = np.where(((angle * 5.0 / math.pi) % 1.0) < 0.5, outer_radius, inner_radius)
        star_mask = radius <= star_radius
        ring_mask = (radius >= 0.18) & (radius <= 0.26)
        slit_mask = (np.abs(x) <= 0.06) & (np.abs(y) <= 0.85)
        diagonal_mask = np.abs(y - 0.45 * x) <= 0.05
        circle_hole = (x + 0.28) ** 2 + (y - 0.24) ** 2 <= 0.09 ** 2

        aperture = np.zeros((self._size, self._size), dtype=np.float64)
        aperture[star_mask] = 1.0
        aperture[ring_mask] = 1.0
        aperture[slit_mask] = 1.0
        aperture[diagonal_mask] = 1.0
        aperture[circle_hole] = 0.0
        return aperture

    def save(self, npy_path: Path, image_path: Path) -> None:
        aperture = self.generate()
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, aperture)
        Image.fromarray((aperture * 255.0).astype(np.uint8), mode='L').save(image_path)


def main() -> None:
    generator = DemoApertureGenerator(size=512)
    generator.save(Path('examples/demo_aperture.npy'), Path('examples/demo_aperture.png'))
    print('Demo aperture generated: examples/demo_aperture.npy and examples/demo_aperture.png')


if __name__ == '__main__':
    main()
