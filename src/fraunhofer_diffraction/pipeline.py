\
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DiffractionConfig:
    wavelength_m: float
    distance_m: float
    pixel_size_m: float
    normalize_aperture: bool
    invert_input: bool
    log_floor: float


@dataclass(frozen=True)
class DiffractionSummary:
    wavelength_m: float
    distance_m: float
    pixel_size_m: float
    aperture_shape: list[int]
    intensity_max: float
    intensity_min: float
    center_intensity: float
    x_extent_mm: float
    y_extent_mm: float


class AmplitudeDistributionLoader:
    def __init__(self, normalize_aperture: bool, invert_input: bool) -> None:
        self._normalize_aperture = normalize_aperture
        self._invert_input = invert_input

    def load(self, file_path: Path) -> np.ndarray:
        suffix = file_path.suffix.lower()
        if suffix == '.npy':
            return self._load_npy(file_path)
        if suffix in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
            return self._load_image(file_path)
        raise ValueError(
            'Unsupported input format. Use a 2D amplitude distribution in .npy format '
            'or a grayscale image file (.png, .jpg, .bmp, .tif).'
        )

    def _load_npy(self, file_path: Path) -> np.ndarray:
        aperture = np.load(file_path, allow_pickle=False)
        aperture = np.asarray(aperture, dtype=np.float64)
        if aperture.ndim != 2:
            raise ValueError(f'Expected a 2D array in {file_path.name}, but got shape {aperture.shape}.')
        return self._postprocess(aperture)

    def _load_image(self, file_path: Path) -> np.ndarray:
        image = Image.open(file_path).convert('L')
        aperture = np.asarray(image, dtype=np.float64)
        return self._postprocess(aperture)

    def _postprocess(self, aperture: np.ndarray) -> np.ndarray:
        if self._normalize_aperture:
            data_min = float(np.min(aperture))
            data_max = float(np.max(aperture))
            if data_max > data_min:
                aperture = (aperture - data_min) / (data_max - data_min)
            else:
                aperture = np.zeros_like(aperture, dtype=np.float64)

        if self._invert_input:
            aperture = 1.0 - aperture

        return aperture.astype(np.float64, copy=False)


class FraunhoferDiffractionAnalyzer:
    def __init__(self, config: DiffractionConfig) -> None:
        self._config = config

    def analyze(self, aperture: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, DiffractionSummary]:
        field = np.fft.fftshift(np.fft.fft2(aperture))
        intensity = np.abs(field) ** 2
        intensity_max = float(np.max(intensity))
        if intensity_max > 0.0:
            intensity = intensity / intensity_max

        y_size, x_size = aperture.shape
        fx = np.fft.fftshift(np.fft.fftfreq(x_size, d=self._config.pixel_size_m))
        fy = np.fft.fftshift(np.fft.fftfreq(y_size, d=self._config.pixel_size_m))

        x_obs = fx * self._config.wavelength_m * self._config.distance_m
        y_obs = fy * self._config.wavelength_m * self._config.distance_m

        summary = DiffractionSummary(
            wavelength_m=self._config.wavelength_m,
            distance_m=self._config.distance_m,
            pixel_size_m=self._config.pixel_size_m,
            aperture_shape=[int(y_size), int(x_size)],
            intensity_max=float(np.max(intensity)),
            intensity_min=float(np.min(intensity)),
            center_intensity=float(intensity[y_size // 2, x_size // 2]),
            x_extent_mm=float((x_obs[-1] - x_obs[0]) * 1000.0) if x_obs.size > 1 else 0.0,
            y_extent_mm=float((y_obs[-1] - y_obs[0]) * 1000.0) if y_obs.size > 1 else 0.0,
        )
        return x_obs, y_obs, intensity, field, aperture, summary


class DiffractionPlotter:
    def __init__(self, output_dir: Path, log_floor: float) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._log_floor = log_floor

    def save_aperture_plot(self, aperture: np.ndarray) -> Path:
        figure = plt.figure(figsize=(7, 7))
        axes = figure.add_subplot(111)
        image = axes.imshow(aperture, cmap='gray', origin='lower')
        axes.set_title('Амплитудное распределение объекта')
        axes.set_xlabel('Пиксели')
        axes.set_ylabel('Пиксели')
        figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
        output_path = self._output_dir / 'aperture.png'
        figure.tight_layout()
        figure.savefig(output_path, dpi=160)
        plt.close(figure)
        return output_path

    def save_intensity_linear_plot(self, x_obs: np.ndarray, y_obs: np.ndarray, intensity: np.ndarray) -> Path:
        figure = plt.figure(figsize=(8, 7))
        axes = figure.add_subplot(111)
        extent = self._build_extent_mm(x_obs, y_obs)
        image = axes.imshow(intensity, cmap='inferno', origin='lower', extent=extent, aspect='auto')
        axes.set_title('Интенсивность дифракции Фраунгофера')
        axes.set_xlabel('x, мм')
        axes.set_ylabel('y, мм')
        figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label='Нормированная интенсивность')
        output_path = self._output_dir / 'intensity_linear.png'
        figure.tight_layout()
        figure.savefig(output_path, dpi=160)
        plt.close(figure)
        return output_path

    def save_intensity_log_plot(self, x_obs: np.ndarray, y_obs: np.ndarray, intensity: np.ndarray) -> Path:
        figure = plt.figure(figsize=(8, 7))
        axes = figure.add_subplot(111)
        extent = self._build_extent_mm(x_obs, y_obs)
        safe_intensity = np.maximum(intensity, self._log_floor)
        image = axes.imshow(np.log10(safe_intensity), cmap='inferno', origin='lower', extent=extent, aspect='auto')
        axes.set_title('Логарифмическая карта интенсивности')
        axes.set_xlabel('x, мм')
        axes.set_ylabel('y, мм')
        figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label='log10(I)')
        output_path = self._output_dir / 'intensity_log.png'
        figure.tight_layout()
        figure.savefig(output_path, dpi=160)
        plt.close(figure)
        return output_path

    def save_cross_section_plot(self, x_obs: np.ndarray, intensity: np.ndarray) -> Path:
        center_row = intensity[intensity.shape[0] // 2, :]
        figure = plt.figure(figsize=(9, 5))
        axes = figure.add_subplot(111)
        axes.plot(x_obs * 1000.0, center_row, linewidth=1.0)
        axes.set_title('Центральное сечение интенсивности')
        axes.set_xlabel('x, мм')
        axes.set_ylabel('Нормированная интенсивность')
        axes.grid(True)
        output_path = self._output_dir / 'intensity_cross_section.png'
        figure.tight_layout()
        figure.savefig(output_path, dpi=160)
        plt.close(figure)
        return output_path

    def _build_extent_mm(self, x_obs: np.ndarray, y_obs: np.ndarray) -> list[float]:
        return [float(x_obs[0] * 1000.0), float(x_obs[-1] * 1000.0), float(y_obs[0] * 1000.0), float(y_obs[-1] * 1000.0)]


class FraunhoferDiffractionApp:
    def __init__(self, config: DiffractionConfig) -> None:
        self._config = config
        self._loader = AmplitudeDistributionLoader(config.normalize_aperture, config.invert_input)
        self._analyzer = FraunhoferDiffractionAnalyzer(config)

    def run(self, input_path: Path, output_dir: Path) -> DiffractionSummary:
        aperture = self._loader.load(input_path)
        x_obs, y_obs, intensity, field, aperture, summary = self._analyzer.analyze(aperture)

        plotter = DiffractionPlotter(output_dir, self._config.log_floor)
        plotter.save_aperture_plot(aperture)
        plotter.save_intensity_linear_plot(x_obs, y_obs, intensity)
        plotter.save_intensity_log_plot(x_obs, y_obs, intensity)
        plotter.save_cross_section_plot(x_obs, intensity)

        self._save_numeric_outputs(output_dir, x_obs, y_obs, intensity, aperture, field, summary)
        return summary

    def _save_numeric_outputs(
        self,
        output_dir: Path,
        x_obs: np.ndarray,
        y_obs: np.ndarray,
        intensity: np.ndarray,
        aperture: np.ndarray,
        field: np.ndarray,
        summary: DiffractionSummary,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / 'aperture.npy', aperture)
        np.save(output_dir / 'intensity.npy', intensity)
        np.save(output_dir / 'field_real.npy', np.real(field))
        np.save(output_dir / 'field_imag.npy', np.imag(field))
        np.save(output_dir / 'x_coordinates_m.npy', x_obs)
        np.save(output_dir / 'y_coordinates_m.npy', y_obs)
        center_row = intensity[intensity.shape[0] // 2, :]
        np.savetxt(
            output_dir / 'intensity_cross_section.csv',
            np.column_stack((x_obs, center_row)),
            delimiter=',',
            header='x_m,normalized_intensity',
            comments='',
        )
        with (output_dir / 'summary.json').open('w', encoding='utf-8') as stream:
            json.dump(asdict(summary), stream, indent=2, ensure_ascii=False)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Model Fraunhofer diffraction for a 2D amplitude distribution.')
    parser.add_argument('--input', required=True, help='Path to a 2D .npy aperture or a grayscale image.')
    parser.add_argument('--output', default='output', help='Directory where results will be saved.')
    parser.add_argument('--wavelength-nm', type=float, default=633.0, help='Wavelength in nanometers.')
    parser.add_argument('--distance-m', type=float, default=1.0, help='Distance from the object plane to the observation plane in meters.')
    parser.add_argument('--pixel-size-um', type=float, default=10.0, help='Physical size of one aperture pixel in micrometers.')
    parser.add_argument('--no-normalize-aperture', action='store_true', help='Disable normalization of the input amplitude distribution to the [0, 1] range.')
    parser.add_argument('--invert-input', action='store_true', help='Invert the amplitude distribution after loading.')
    parser.add_argument('--log-floor', type=float, default=1e-8, help='Lower bound used before taking log10 of intensity.')
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    config = DiffractionConfig(
        wavelength_m=args.wavelength_nm * 1e-9,
        distance_m=args.distance_m,
        pixel_size_m=args.pixel_size_um * 1e-6,
        normalize_aperture=not args.no_normalize_aperture,
        invert_input=args.invert_input,
        log_floor=args.log_floor,
    )
    app = FraunhoferDiffractionApp(config)
    summary = app.run(Path(args.input), Path(args.output))
    print('Fraunhofer diffraction simulation completed.')
    print(f'Aperture shape: {tuple(summary.aperture_shape)}')
    print(f'Center intensity: {summary.center_intensity:.6f}')
    print(f'Intensity range: [{summary.intensity_min:.6e}, {summary.intensity_max:.6e}]')
    print(f'Observation plane width: {summary.x_extent_mm:.6f} mm')
    print(f'Observation plane height: {summary.y_extent_mm:.6f} mm')


if __name__ == '__main__':
    main()
