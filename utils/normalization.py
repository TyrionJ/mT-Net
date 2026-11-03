import numpy as np


def min_max(data):
    _min, _max = data.min(), data.max()
    return (data - _min) / (_max - _min)


def mean_std(data):
    return (data - data.mean()) / data.std()


class ZScoreNormalization:
    @staticmethod
    def run(image: np.ndarray, seg: np.ndarray):
        mask = seg >= 0
        mean = image[mask].mean()
        std = image[mask].std()
        image[mask] = (image[mask] - mean) / (max(std, 1e-8))

        return image


class ForeNormalization:
    @staticmethod
    def run(image: np.ndarray, foreground_properties: dict) -> np.ndarray:
        mean_intensity = foreground_properties['mean']
        std_intensity = foreground_properties['std']
        lower = foreground_properties['percentile_00_5']
        upper = foreground_properties['percentile_99_5']

        image = image.clip(lower, upper)
        image = (image - mean_intensity) / max(std_intensity, 1e-8)

        return image
