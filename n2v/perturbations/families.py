"""The perturbations with one parameter."""

import math
from typing import Optional, Tuple

import numpy as np
from scipy.special import cosdg, sindg

from n2v.perturbations._common import as_image, positive_integer
from n2v.perturbations.path import PathPerturbation


# ---- moving the image ----------------------------------------------------------------------------------------------

def _bilinear(image: np.ndarray, rows: np.ndarray, columns: np.ndarray, fill=0.) -> np.ndarray:
    """Bilinear interpolation with the given exterior colour."""
    image, i, j = _located(image, np.floor(rows), np.floor(columns), fill)
    down, right = (rows - np.floor(rows))[:, None], (columns - np.floor(columns))[:, None]
    # Points beyond the frame have the same colour at all four corners.
    top = _at(image, i, j) * (1 - right) + _at(image, i, j + 1) * right
    bottom = _at(image, i + 1, j) * (1 - right) + _at(image, i + 1, j + 1) * right
    return top * (1 - down) + bottom * down


def _located(image: np.ndarray, i: np.ndarray, j: np.ndarray, fill: float):
    """Frame the image directly. Subtracting a large fill can erase interior pixels."""
    framed = np.pad(image, ((0, 0), (2, 2), (2, 2)), constant_values=fill)
    h, w = image.shape[1:]
    return framed, np.clip(i, -2, h).astype(np.int64) + 2, np.clip(j, -2, w).astype(np.int64) + 2


def _at(image: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """The pixels at (i, j) for every value of the parameter, as (S, channels, height, width)."""
    return image[:, i, j].transpose(1, 0, 2, 3)


class _Motion(PathPerturbation):
    """Every pixel is read at a point that moves with the parameter.

    `_points(values)` gives the row and the column of the point for each
    pixel and their first derivatives, each (S, height, width), in pixels
    from the center. `_bend(middle, half)` bounds the second derivatives.
    """
    _leaves_range = False

    def __init__(self, image, values, *, fill: float = 0.0, clip=(0.0, 1.0), normalize=None) -> None:
        super().__init__(image, values, clip=clip, normalize=normalize)
        self.fill = float(fill)
        if clip is not None and not self._setting.clip[0] <= self.fill <= self._setting.clip[1]:
            raise ValueError(f"fill must be a pixel value within clip, got {fill!r}")
        h, w = self.image.shape[1:]
        self._rows, self._columns = np.meshgrid(np.arange(h) - (h - 1) / 2, np.arange(w) - (w - 1) / 2, indexing="ij")

    def _points(self, values: np.ndarray):
        raise NotImplementedError

    def _bend(self, middle: np.ndarray, half: float):
        raise NotImplementedError

    def _images(self, values: np.ndarray) -> np.ndarray:
        r, c, _, _ = self._points(values)
        h, w = self.image.shape[1:]
        return _bilinear(self.image, r + (h - 1) / 2, c + (w - 1) / 2, self.fill)

    def _intervals(self, low: float, high: float) -> int:
        # A point may cross a fifth of a pixel per interval.
        _, _, dr, dc = self._points(np.array([low, (low + high) / 2, high]))
        return int(np.clip(np.ceil(5 * (high - low) * max(np.abs(dr).max(), np.abs(dc).max())), 16, 512))

    def _slopes(self, middle, half):
        """Bounds of the derivative of every pixel: the chain rule for the image at a moving point."""
        r, c, dr, dc = self._points(middle)
        bend_r, bend_c = self._bend(middle, half)
        h, w = self.image.shape[1:]
        r, c = r + (h - 1) / 2, c + (w - 1) / 2
        # How far the point can move from its place at the middle. The last term covers rounding.
        spread_r = (np.abs(dr) + bend_r * half) * half + 1e-9
        spread_c = (np.abs(dc) + bend_c * half) * half + 1e-9
        r0, r1, c0, c1 = r - spread_r, r + spread_r, c - spread_c, c + spread_c

        # The pixel is a bilinear function on each cell that its point may visit. The derivative along the rows is
        # linear in the column there, so its range comes from the two ends of the columns, and the other way round.
        shape = (len(middle),) + self.image.shape
        ranges = [np.full(shape, np.inf), np.full(shape, -np.inf), np.full(shape, np.inf), np.full(shape, -np.inf)]
        first_i, first_j, last_i, last_j = np.floor(r0), np.floor(c0), np.floor(r1), np.floor(c1)
        for down in range(int(np.max(last_i - first_i)) + 1):
            for right in range(int(np.max(last_j - first_j)) + 1):
                i, j = first_i + down, first_j + right
                visited = ((i <= last_i) & (j <= last_j))[:, None]
                framed, a, b = _located(self.image, i, j, self.fill)
                corners = [[_at(framed, a + di, b + dj) for dj in (0, 1)] for di in (0, 1)]
                along = [corners[1][k] - corners[0][k] for k in (0, 1)]         # down the rows, at both columns
                across = [corners[k][1] - corners[k][0] for k in (0, 1)]        # along the columns, at both rows
                for k, (at_ends, start, stop) in enumerate(((along, c0 - j, c1 - j), (across, r0 - i, r1 - i))):
                    for weight in (np.clip(start, 0, 1)[:, None], np.clip(stop, 0, 1)[:, None]):
                        value = at_ends[0] * (1 - weight) + at_ends[1] * weight
                        ranges[2 * k] = np.where(visited, np.minimum(ranges[2 * k], value), ranges[2 * k])
                        ranges[2 * k + 1] = np.where(visited, np.maximum(ranges[2 * k + 1], value), ranges[2 * k + 1])

        # The derivative of a pixel is the sum over both axes of slope times speed, each within its range.
        least = most = 0.0
        for low, high, speed, bend in ((ranges[0], ranges[1], dr, bend_r), (ranges[2], ranges[3], dc, bend_c)):
            speeds = (speed - bend * half)[:, None], (speed + bend * half)[:, None]
            products = [a * b for a in (low, high) for b in speeds]
            least = least + np.minimum.reduce(products)
            most = most + np.maximum.reduce(products)
        return least, most


class Rotation(_Motion):
    """The image turned about its center, counterclockwise, by an angle in degrees.

    Pixels are interpolated between their four neighbours (bilinear), as by
    `torchvision.transforms.functional.rotate` in that mode.

    Args:
        image: The image, (channels, height, width).
        degrees: The range (low, high) of the angle.
        fill: The color outside the image.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """
    unit = " degrees"

    def __init__(self, image, degrees: Tuple[float, float], *, fill: float = 0.0, clip=(0.0, 1.0), normalize=None) -> None:
        super().__init__(image, degrees, fill=fill, clip=clip, normalize=normalize)

    def _points(self, values):
        a, turn = np.deg2rad(values)[:, None, None], math.pi / 180
        r = np.sin(a) * self._columns + np.cos(a) * self._rows
        c = np.cos(a) * self._columns - np.sin(a) * self._rows
        return r, c, turn * c, -turn * r

    def _bend(self, middle, half):
        # The second derivatives are -r and -c, which are at most the distance from the center.
        distance = np.hypot(self._rows, self._columns)[None] * (math.pi / 180) ** 2
        return distance, distance


class Translation(_Motion):
    """The image moved by a distance in pixels.

    Args:
        image: The image, (channels, height, width).
        pixels: The range (low, high) of the distance.
        direction: (rows, columns) per unit of the distance: (1, 0) moves the
            image down and (0, 1) to the right.
        fill: The color outside the image.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """
    unit = " pixels"

    def __init__(self, image, pixels: Tuple[float, float], direction: Tuple[float, float] = (0, 1), *,
                 fill: float = 0.0, clip=(0.0, 1.0), normalize=None) -> None:
        super().__init__(image, pixels, fill=fill, clip=clip, normalize=normalize)
        self.direction = tuple(float(v) for v in direction)
        if len(self.direction) != 2 or not np.all(np.isfinite(self.direction)) or not any(self.direction):
            raise ValueError(f"direction must be two numbers (rows, columns), not both 0, got {direction!r}")

    def _points(self, values):
        t, one = values[:, None, None], np.ones((len(values),) + self._rows.shape)
        down, right = self.direction
        return self._rows - t * down, self._columns - t * right, -down * one, -right * one

    def _bend(self, middle, half):
        zero = np.zeros((1,) + self._rows.shape)
        return zero, zero


class Scaling(_Motion):
    """The image enlarged about its center by a factor.

    Args:
        image: The image, (channels, height, width).
        factors: The range (low, high) of the factor, at least 0.01. Above
            1 the image grows, below 1 it shrinks and `fill` surrounds it.
        fill: The color outside the image.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """

    def __init__(self, image, factors: Tuple[float, float], *, fill: float = 0.0, clip=(0.0, 1.0), normalize=None) -> None:
        super().__init__(image, factors, fill=fill, clip=clip, normalize=normalize)
        if self.range[0] <= 0:
            raise ValueError(f"The factors must be positive, got {factors!r}")
        if self.range[0] < 0.01:
            raise ValueError(f"The factors must be at least 0.01, got {factors!r}")

    def _points(self, values):
        t = values[:, None, None]
        r, c = self._rows / t, self._columns / t
        return r, c, -r / t, -c / t

    def _bend(self, middle, half):
        least = np.maximum(middle - half, self.range[0] * (1 - 1e-9))[:, None, None]
        return 2 * np.abs(self._rows) / least ** 3, 2 * np.abs(self._columns) / least ** 3


# ---- blur ----------------------------------------------------------------------------------------------------------

class GaussianBlur(PathPerturbation):
    """The image blurred by a Gaussian of a width sigma, in pixels.

    The image is mirrored at its edges, as by
    `torchvision.transforms.functional.gaussian_blur`.

    Args:
        image: The image, (channels, height, width).
        sigma: The range (low, high) of the width. 0 is no blur.
        radius: The kernel reaches this many pixels to each side, for every
            width. By default three times the largest width, rounded up.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """
    _leaves_range = False

    def __init__(self, image, sigma: Tuple[float, float], *, radius: Optional[int] = None, clip=(0.0, 1.0),
                 normalize=None) -> None:
        super().__init__(image, sigma, clip=clip, normalize=normalize)
        if self.range[0] < 0:
            raise ValueError(f"The width of the blur must not be negative, got {sigma!r}")
        self.radius = max(1, math.ceil(3 * self.range[1])) if radius is None else positive_integer("radius", radius)
        if self.radius >= min(self.image.shape[1:]):
            raise ValueError(f"The kernel reaches {self.radius} pixels to each side, too far for an image of "
                             f"{self.image.shape[1]}x{self.image.shape[2]}. Pass a smaller radius")
        k = self.radius
        padded = np.pad(self.image, ((0, 0), (k, k), (k, k)), mode="reflect")
        self._level = (self.image.max() + self.image.min()) / 2
        self._padded = padded - self._level         # the weights add up to 1, so the level passes through
        self._steps = np.abs(np.arange(-k, k + 1)).astype(np.float64)

    def _weights(self, sigma: np.ndarray):
        """exp(-k^2 / (2 sigma^2)) and its derivative in sigma, (S, 2 radius + 1)."""
        s = np.maximum(sigma, 1e-3)[:, None]        # below, every weight but the middle one is 0 in float64
        g = np.exp(-self._steps ** 2 / (2 * s ** 2))
        return g, g * self._steps ** 2 / s ** 3

    def _filtered(self, image: np.ndarray, down: np.ndarray, across: np.ndarray) -> np.ndarray:
        """The image filtered with one kernel per value down the rows and one along the columns."""
        size = 2 * self.radius + 1
        windows = np.lib.stride_tricks.sliding_window_view(image, size, axis=2)         # (C, H + 2k, W, size)
        rows = np.einsum("chwk,sk->schw", windows, across)
        windows = np.lib.stride_tricks.sliding_window_view(rows, size, axis=2)          # (S, C, H, W, size)
        return np.einsum("schwk,sk->schw", windows, down)

    def _images(self, values):
        g, _ = self._weights(values)
        w = g / g.sum(axis=1, keepdims=True)
        found = self._filtered(self._padded, w, w) + self._level
        found[values == 0] = self.image
        return found

    def _weight_ranges(self, middle: np.ndarray, half: float):
        """The weights of the kernel and their derivatives at the middles, and how far each moves within `half`."""
        g, slope = self._weights(middle)
        total = g.sum(axis=1, keepdims=True)
        w = g / total
        # Quotient rule for w = g / sum(g).
        dw = (slope - w * slope.sum(axis=1, keepdims=True)) / total

        # Ranges of the weights and of their derivatives for every width within `half` of the middle.
        low, high = np.maximum(middle - half, 0.0), middle + half
        (g0, d0), (g1, d1) = self._weights(low), self._weights(high)
        peak = self._steps / math.sqrt(3)           # g' grows with sigma up to here and falls after it
        top = np.maximum(d0, d1)
        between = (peak >= low[:, None]) & (peak <= high[:, None]) & (self._steps > 0)
        at_peak = np.where(self._steps > 0, math.exp(-1.5) * 3 * math.sqrt(3) / np.maximum(self._steps, 1), 0.0)
        top, bottom = np.where(between, np.maximum(top, at_peak), top), np.minimum(d0, d1)
        # g grows with sigma. The least weight has its own g smallest and all others largest, and the largest
        # weight the other way round.
        w0 = g0 / (g0 + g1.sum(axis=1, keepdims=True) - g1)
        w1 = g1 / (g1 + g0.sum(axis=1, keepdims=True) - g0)
        # The same quotient rule in interval arithmetic: bounds of the numerator, over those of the sum.
        numbers = bottom - w1 * top.sum(axis=1, keepdims=True), top - w0 * bottom.sum(axis=1, keepdims=True)
        sums = g0.sum(axis=1, keepdims=True), g1.sum(axis=1, keepdims=True)
        dw0 = np.minimum(numbers[0] / sums[0], numbers[0] / sums[1])
        dw1 = np.maximum(numbers[1] / sums[0], numbers[1] / sums[1])
        far_w, far_dw = np.maximum(w1 - w, w - w0), np.maximum(dw1 - dw, dw - dw0)
        return w, dw, w1, far_w, far_dw

    def _slopes(self, middle, half):
        w, dw, w1, far_w, far_dw = self._weight_ranges(middle, half)
        # p' = [dw, w] + [w, dw], where [u, v] filters with u down and with v across.
        at_middle = self._filtered(self._padded, dw, w) + self._filtered(self._padded, w, dw)
        size = np.abs(self._padded)
        room = (self._filtered(size, far_dw, w1) + self._filtered(size, np.abs(dw), far_w)
                + self._filtered(size, w1, far_dw) + self._filtered(size, far_w, np.abs(dw))) + 1e-12
        return at_middle - room, at_middle + room


# ---- mixing with a second image, light -------------------------------------------------------------------------------

class Blend(PathPerturbation):
    """The image mixed with a second one: (1 - t) image + t target.

    The perturbed images lie on a line, so the set has no error, and
    `n2v.reach` with the exact method decides a property of a ReLU network.
    Any change whose full strength is known can be verified for every
    strength in this way.

    Args:
        image: The image, (channels, height, width).
        target: The second image.
        strength: The range (low, high) of t.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """

    def __init__(self, image, target, strength: Tuple[float, float] = (0.0, 1.0), *, clip=(0.0, 1.0),
                 normalize=None) -> None:
        super().__init__(image, strength, clip=clip, normalize=normalize)
        self.target = as_image(target, "target")
        if self.target.shape != self.image.shape:
            raise ValueError(f"The target has the shape {self.target.shape} and the image {self.image.shape}")
        limits = self._setting.clip
        self._leaves_range = not (0 <= self.range[0] and self.range[1] <= 1 and (
            limits is None or (self.target.min() >= limits[0] and self.target.max() <= limits[1])))

    def _images(self, values):
        t = values[:, None, None, None]
        return (1 - t) * self.image + t * self.target

    def _slopes(self, middle, half):
        slope = np.broadcast_to(self.target - self.image, (len(middle),) + self.image.shape)
        return slope, slope


class Haze(Blend):
    """The image under haze: mixed with one color.

    Args:
        image: The image, (channels, height, width).
        density: The range (low, high) of the share of the haze, from 0 for
            none to 1 for nothing else.
        color: The color of the haze, one number or one per channel.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """

    def __init__(self, image, density: Tuple[float, float], *, color=1.0, clip=(0.0, 1.0), normalize=None) -> None:
        image = as_image(image)
        color = np.asarray(color, dtype=np.float64).reshape(-1, 1, 1)
        super().__init__(image, np.broadcast_to(color, image.shape), density, clip=clip, normalize=normalize)


class MotionBlur(Blend):
    """The image blurred along a line, as by a camera that moves.

    Args:
        image: The image, (channels, height, width).
        length: The length of the line in pixels, an integer.
        angle: The direction of the line in degrees, counterclockwise from
            the horizontal.
        strength: The range (low, high) of the blur, from 0 for none to 1
            for the average along the whole line.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """

    def __init__(self, image, length: int, *, angle: float = 0.0, strength: Tuple[float, float] = (0.0, 1.0),
                 clip=(0.0, 1.0), normalize=None) -> None:
        image, length = as_image(image), positive_integer("length", length)
        padded = np.pad(image, ((0, 0), (length, length), (length, length)), mode="edge")
        h, w = image.shape[1:]
        rows, columns = np.meshgrid(np.arange(h) + length, np.arange(w) + length, indexing="ij")
        steps = (np.arange(length) - (length - 1) / 2)[:, None, None]
        # Reduce large integers before conversion to float. Degree functions
        # keep the zero component of a cardinal direction exactly zero.
        if isinstance(angle, (int, np.integer)):
            angle = int(angle) % 360
        if not math.isfinite(angle):
            raise ValueError("angle must be finite")
        a = math.remainder(angle, 360)
        average = _bilinear(padded, rows - sindg(a) * steps, columns + cosdg(a) * steps).mean(axis=0)
        super().__init__(image, np.clip(average, image.min(), image.max()), strength, clip=clip, normalize=normalize)


class Brightness(PathPerturbation):
    """A number added to every pixel.

    Args:
        image: The image, (channels, height, width).
        added: The range (low, high) of the number.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """

    def __init__(self, image, added: Tuple[float, float], *, clip=(0.0, 1.0), normalize=None) -> None:
        super().__init__(image, added, clip=clip, normalize=normalize)

    def _images(self, values):
        return self.image + values[:, None, None, None]

    def _slopes(self, middle, half):
        one = np.ones((len(middle),) + self.image.shape)
        return one, one


class Contrast(PathPerturbation):
    """The distance of every pixel from the mean of the image, times a factor.

    Args:
        image: The image, (channels, height, width).
        factors: The range (low, high) of the factor. 1 is no change, 0 a
            gray image.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """

    def __init__(self, image, factors: Tuple[float, float], *, clip=(0.0, 1.0), normalize=None) -> None:
        super().__init__(image, factors, clip=clip, normalize=normalize)
        self._mean = self.image.mean()

    def _images(self, values):
        return self._mean + values[:, None, None, None] * (self.image - self._mean)

    def _slopes(self, middle, half):
        slope = np.broadcast_to(self.image - self._mean, (len(middle),) + self.image.shape)
        return slope, slope


class Gamma(PathPerturbation):
    """Every pixel to the power of an exponent, which darkens the image above 1 and lightens it below.

    Args:
        image: The image, (channels, height, width), without negative pixels.
        exponents: The range (low, high) of the exponent.
        clip: As in PathPerturbation.
        normalize: As in PathPerturbation.
    """

    def __init__(self, image, exponents: Tuple[float, float], *, clip=(0.0, 1.0), normalize=None) -> None:
        super().__init__(image, exponents, clip=clip, normalize=normalize)
        if self.range[0] <= 0:
            raise ValueError(f"The exponents must be positive, got {exponents!r}")
        if self.image.min() < 0:
            raise ValueError("A gamma correction needs an image without negative pixels")
        self._log = np.log(np.where(self.image > 0, self.image, 1.0))

    def _images(self, values):
        return self.image ** values[:, None, None, None]

    def _slopes(self, middle, half):
        # x^t log(x) grows with t for every x.
        low = np.maximum(middle - half, 0.0)
        return self._images(low) * self._log - 1e-12, self._images(middle + half) * self._log + 1e-12
