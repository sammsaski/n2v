"""A perturbation with one parameter, as image stars.

An image under a perturbation with one parameter t, such as an angle, moves
along a curve in the space of images. The range of t is cut into pieces. On a
piece each pixel is replaced by a line in t plus an error that is bounded for
every t of the piece:

    |pixel(t) - (a t + b)| <= e

The star has one variable for t, which all pixels share, and one for the
error of each pixel. The method is that of DeepG (Balunovic et al.,
Certifying Geometric Robustness of Neural Networks, NeurIPS 2019), with a
bound from derivatives in place of their sampling and optimization.

The bound: the piece is cut again into short intervals. On each one the
derivative of the pixel lies in a known range [p, q], so that
pixel(t) - (a t + b) is within max(|p - a|, |q - a|) h of its value in the
middle, where h is half the length of the interval.
"""

import time
from typing import List, Optional, Tuple

import numpy as np

from n2v.perturbations._common import ROUNDING, Question, Setting, joined, positive_integer
from n2v.perturbations.results import PerturbationResult
from n2v.sets import ImageStar

# How many pixels times intervals are worked on at once.
_BLOCK = 4_000_000
# A shorter range, relative to the size of its ends, is too close to the rounding of the parameter.
_NARROWEST = 1e-9
_LARGEST = 1e6


class PathPerturbation:
    """An image under a perturbation with one parameter.

    A subclass gives two methods, for S values of the parameter at once and
    without the clipping, which this class adds:

    - `_images(values)`: the perturbed images (S, channels, height, width).
    - `_slopes(middle, half)`: a lower and an upper bound of the derivative
      of every pixel for all parameters within `half` of `middle`, each
      (S, channels, height, width). The pixels must be continuous in the
      parameter, and differentiable except at some points.

    Args:
        image: The image as the network takes it, (channels, height, width).
            A matrix is a gray image, and a batch of one image is taken too.
        values: The range (low, high) of the parameter, at least 1e-9 wide.
        clip: The range of a pixel, (0, 1) by default. A perturbed pixel
            outside is set to the nearer end. None for no limit.
        normalize: (mean, std), one number per channel or one for all, if
            the network takes (image - mean) / std. The perturbation acts
            before.
    """
    #: The unit of the parameter in messages.
    unit = ""
    # Whether a perturbed pixel can leave the range of the image, so that it has to be clipped.
    _leaves_range = True

    def __init__(self, image, values: Tuple[float, float], *, clip: Optional[Tuple[float, float]] = (0.0, 1.0),
                 normalize=None) -> None:
        self._setting = Setting(image, clip, normalize)
        low, high = (float(v) for v in values)
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError(f"The range of the parameter must be (low, high) with low < high, got {values!r}")
        if max(-low, high) > _LARGEST:
            raise ValueError(f"The range of the parameter, ({low!r}, {high!r}), reaches beyond {_LARGEST:g}")
        self._narrowest = _NARROWEST * max(1.0, -low, high)
        if high - low < self._narrowest:
            raise ValueError(f"The range of the parameter, ({low!r}, {high!r}), is narrower than {self._narrowest:g}. "
                             f"For one value, apply(value) gives the image")
        self.range = (low, high)

    @property
    def image(self) -> np.ndarray:
        """The image without the perturbation, (channels, height, width)."""
        return self._setting.image

    def _images(self, values: np.ndarray) -> np.ndarray:
        """The perturbed images for S values, before clipping: (S, channels, height, width)."""
        raise NotImplementedError

    def _slopes(self, middle: np.ndarray, half: float) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds (least, most) of the derivative of every pixel by the parameter, for all values within `half` of
        each middle.
        """
        raise NotImplementedError

    def _intervals(self, low: float, high: float) -> int:
        """Into how many short intervals a piece is cut for the bound of the error."""
        return 24

    def _clipped(self, images: np.ndarray) -> np.ndarray:
        """The images cut to the range of a pixel, if they can leave it at all."""
        clip = self._setting.clip
        return images if clip is None or not self._leaves_range else np.clip(images, *clip)

    def apply(self, value: float) -> np.ndarray:
        """The perturbed image as the network takes it, (channels, height, width)."""
        return self._setting.normalized(self._clipped(self._images(np.array([float(value)]))))[0]

    def cuts(self, pieces: int) -> np.ndarray:
        """The ends of the pieces of `sets(pieces)`, one more than there are pieces."""
        pieces, width = positive_integer("pieces", pieces), self.range[1] - self.range[0]
        if width / pieces < 1e-3 * self._narrowest:
            raise ValueError(f"{pieces} pieces are too many for a range that is {width:g} wide")
        return np.linspace(*self.range, pieces + 1)

    def sets(self, pieces: int = 1) -> List[ImageStar]:
        """Image stars that together hold every perturbed image.

        Args:
            pieces: In how many equal parts the range of the parameter is
                cut, with one star each. More parts leave less error.

        Returns:
            The stars in the order of the parameter. The first variable of a
            star is the parameter, from -1 at the low end of the part to 1
            at its high end. The others are the errors of the pixels.
        """
        cuts = self.cuts(pieces)
        return [self._star(low, high) for low, high in zip(cuts, cuts[1:])]

    def _star(self, low: float, high: float) -> ImageStar:
        """The image star of one piece of the range.

        Every pixel is written as slope * s + offset, with an error of its own. The error is proven: the pixel
        is evaluated at the middles of many short intervals, and the bounds of its derivative cover the rest of
        each interval.
        """
        count = self._intervals(low, high)
        ends = np.linspace(low, high, count + 1)
        middle = (ends[:-1] + ends[1:]) / 2
        half = (high - low) / (2 * count) * (1.0 + 1e-9) + 1e-15 * max(abs(low), abs(high))
        length = (high - low) / 2                       # the parameter is center + length * s with s in [-1, 1]
        center = (low + high) / 2
        s = ((middle - center) / length)[:, None, None, None]

        first, last = self._clipped(self._images(np.array([low, high])))
        size, slopes = 1.0 + np.maximum(np.abs(first), np.abs(last)), [(last - first) / 2]
        chunks = max(1, _BLOCK // first.size)
        parts = [self._interval_bounds(middle[i:i + chunks], half) for i in range(0, count, chunks)]
        value, least, most = (np.concatenate([part[k] for part in parts]) for k in range(3))
        # A second line, fitted to all middles, is better for a pixel that bends.
        slopes.append(np.sum(s * value, axis=0) / max(np.sum(s ** 2), 1e-300) if count > 1 else slopes[0])

        slope = offset = error = None
        # Per pixel, keep the line with the smaller error. Within an interval, the pixel minus the line moves by
        # at most `miss` from its value at the middle.
        for a in slopes:
            rest = value - a * s
            miss = np.maximum(np.abs(least * length - a), np.abs(most * length - a)) * (half / length)
            top, bottom = np.max(rest + miss, axis=0), np.min(rest - miss, axis=0)
            b, e = (top + bottom) / 2, (top - bottom) / 2
            if slope is None:
                slope, offset, error = a, b, e
            else:
                better = e < error
                slope, offset, error = (np.where(better, new, old) for new, old in ((a, slope), (b, offset), (e, error)))
        return self._as_star(slope, offset, error, 4 * ROUNDING * size)

    def _interval_bounds(self, middle: np.ndarray, half: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The clipped images at the middles, and bounds of their derivatives within `half` of them."""
        value = self._images(middle)
        least, most = self._slopes(middle, half)
        clip = self._setting.clip
        if clip is None or not self._leaves_range:
            return value, least, most
        # A pixel that stays outside does not move. One that may cross an end moves as before or not at all. A pixel
        # that starts at an end, such as a black one, may seem to cross it by a rounding error: `_star` adds a bound
        # for that, so it counts as inside or as outside.
        reach, near = np.maximum(np.abs(least), np.abs(most)) * half, ROUNDING * (1.0 + np.abs(value))
        inside = (value - reach >= clip[0] - near) & (value + reach <= clip[1] + near)
        outside = (value + reach <= clip[0] + near) | (value - reach >= clip[1] - near)
        least = np.where(inside, least, np.where(outside, 0.0, np.minimum(least, 0.0)))
        most = np.where(inside, most, np.where(outside, 0.0, np.maximum(most, 0.0)))
        return np.clip(value, *clip), least, most

    def _as_star(self, slope, offset, error, slack) -> ImageStar:
        """The star of the normalized pixels slope * s + offset, each off by at most error + slack."""
        setting = self._setting
        # An error of the size of the rounding needs no variable of its own.
        small = error <= slack
        slack = slack + np.where(small, error, 0.0)
        offset, slope = setting.normalized(offset), slope / setting.std
        error, slack = np.where(small, 0.0, error) / setting.std * (1.0 + 1e-12), slack / setting.std * (1.0 + 1e-12)
        slack += setting.normalization_error(np.abs(offset) + np.abs(slope) + error + slack)
        offset, slope, error, slack = (a.transpose(1, 2, 0) for a in (offset, slope, error, slack))
        rows = np.flatnonzero(error)
        V = np.zeros(offset.shape + (2 + len(rows),))
        V[..., 0], V[..., 1] = offset, slope
        V.reshape(-1, V.shape[-1])[rows, 2 + np.arange(len(rows))] = error.reshape(-1)[rows]
        n = V.shape[-1] - 1
        return ImageStar._trusted(V, np.zeros((0, n)), np.zeros((0, 1)), np.full((n, 1), -1.0), np.ones((n, 1)),
                                  rounding_radius=np.ascontiguousarray(slack))

    def verify(self, model, label: Optional[int] = None, *, unsafe=None, config=None, pieces: int = 4,
               max_pieces: int = 100, samples: int = 200) -> PerturbationResult:
        """Does the network keep its answer for every value of the parameter?

        First `samples` perturbed images are run through the network. If none
        breaks the property, the sets of the pieces go through it, with the
        approximate method. A piece without a proof is halved and tried
        again. Linear programs are used only for pieces that were halved
        three times, because a shorter piece is the cheaper way to a proof.

        Args:
            model: A torch module, an n2v.NeuralNetwork or the path of an
                ONNX file.
            label: The class whose score must stay the largest.
            unsafe: In place of `label`, the outputs that must not occur: a
                HalfSpace, a list of HalfSpaces or another form of a
                property of n2v.
            config: An n2v.ReachConfig for the reach of each piece.
            pieces: The number of pieces to begin with.
            max_pieces: How many sets may go through the network.
            samples: How many values of the parameter to try first, evenly
                spaced over the range; 0 for none.

        Returns:
            A PerturbationResult. If its verdict is 'UNKNOWN', `open` names
            the parts of the range without a proof.

        Example:
            >>> print(n2v.perturbations.Rotation(image, (-5, 5)).verify(net, label=7))
        """
        started = time.perf_counter()
        question = Question(model, self.apply(self.range[0]), label, unsafe, config)
        waiting, too_short = list(zip(self.cuts(pieces), self.cuts(pieces)[1:])), []
        max_pieces, samples = positive_integer("max_pieces", max_pieces), positive_integer("samples", samples, 0)
        done, whole = 0, waiting[0][1] - waiting[0][0]

        def answer(verdict, reason, parameter=None, image=None, left=()):
            return PerturbationResult(verdict, reason, parameter, image, left, done, time.perf_counter() - started)

        values = np.linspace(*self.range, samples) if samples else np.empty(0)
        for part in np.array_split(values, max(1, len(values) * self.image.size // _BLOCK + 1)):
            if len(part):
                images = np.stack([self.apply(value) for value in part])
                found = question.broken(images)
                if found is not None:
                    return answer('SAT', f"the image at {part[found]:g}{self.unit} breaks the property",
                                  float(part[found]), images[found])

        # First in, first out, so that the longest pieces come first.
        while waiting and done < max_pieces:
            low, high = waiting.pop(0)
            done += 1
            # A sixth lies between the lengths after two and after three halvings.
            if not question.proves(self._star(low, high), programs=high - low < whole / 6):
                middle = (low + high) / 2
                if min(middle - low, high - middle) < self._narrowest:
                    too_short.append((low, high))
                else:
                    waiting += [(low, middle), (middle, high)]
        waiting += too_short
        low, high = self.range
        if not waiting:
            return answer('UNSAT', f"{question.about}, for every value from {low:g} to {high:g}{self.unit}")
        left = joined([(float(a), float(b)) for a, b in waiting])
        shown = ", ".join(f"{a:g} to {b:g}{self.unit}" for a, b in left[:3]) + (", ..." if len(left) > 3 else "")
        return answer('UNKNOWN', f"no proof and no counterexample for {shown}", left=left)

    def __repr__(self) -> str:
        c, h, w = self.image.shape
        return f"{type(self).__name__}(image {c}x{h}x{w}, {self.range[0]:g} to {self.range[1]:g}{self.unit})"
