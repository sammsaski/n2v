"""A patch over a part of the image."""

import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from n2v.perturbations._common import Question, Setting, positive_integer
from n2v.perturbations.results import PerturbationResult
from n2v.sets import ImageStar


class Occlusion:
    """An image with a patch over it, at any of a list of positions.

    Args:
        image: The image as the network takes it, (channels, height, width).
        size: (height, width) of the patch in pixels.
        values: The color of the patch: a range (low, high), from which each
            of its pixels takes any value, or one number, within `clip`.
        positions: The (row, column) of the upper left corner of the patch,
            a list. By default every position inside the image.
        stride: For the default positions, the step between two of them. The
            last row and the last column are always among them.
        clip: The range of a pixel, (0, 1) by default, or None.
        normalize: (mean, std) if the network takes (image - mean) / std.
    """

    def __init__(self, image, size: Tuple[int, int], *, values=(0.0, 1.0),
                 positions: Optional[Sequence[Tuple[int, int]]] = None, stride: int = 1, clip=(0.0, 1.0),
                 normalize=None) -> None:
        self._setting = Setting(image, clip, normalize)
        height, width = self.image.shape[1:]
        self.size = tuple(positive_integer("size", v) for v in size)
        if len(self.size) != 2 or self.size[0] > height or self.size[1] > width:
            raise ValueError(f"The patch {self.size} does not fit into an image of {height}x{width}")
        low, high = values if np.ndim(values) else (values, values)
        self.values = (float(low), float(high))
        if not (np.all(np.isfinite(self.values)) and low <= high):
            raise ValueError(f"values must be a number or a range (low, high), got {values!r}")
        clip = self._setting.clip
        if clip is not None and (low < clip[0] or high > clip[1]):
            raise ValueError(f"The patch takes values in [{low:g}, {high:g}], outside clip=({clip[0]:g}, {clip[1]:g}). "
                             f"Pass values within it, the range of a pixel as clip, or None as clip")
        rows, columns = height - self.size[0], width - self.size[1]
        if positions is None:
            stride = positive_integer("stride", stride)
            # The last row and column are always included, so that the patch also reaches the far edges.
            positions = [(r, c) for r in sorted({*range(0, rows, stride), rows})
                         for c in sorted({*range(0, columns, stride), columns})]
        self.positions = [(int(r), int(c)) for r, c in positions]
        for r, c in self.positions:
            if not (0 <= r <= rows and 0 <= c <= columns):
                raise ValueError(f"The position ({r}, {c}) puts the patch outside the image")
        if not self.positions:
            raise ValueError("positions must hold at least one position")

    @property
    def image(self) -> np.ndarray:
        """The image without the patch, (channels, height, width)."""
        return self._setting.image

    @property
    def num_positions(self) -> int:
        return len(self.positions)

    def apply(self, position: Tuple[int, int], value) -> np.ndarray:
        """The image with the patch, as the network takes it.

        `value` is a number or an array that fits the patch, (channels,
        height, width)."""
        image, (r, c) = self.image.copy(), position
        image[:, r:r + self.size[0], c:c + self.size[1]] = value
        return self._setting.normalized(image)

    def sets(self) -> List[ImageStar]:
        """One image star per position, with one variable per pixel of the patch."""
        return [self._star(position) for position in self.positions]

    def _star(self, position) -> ImageStar:
        # Outside the patch both images agree, so only the pixels of the patch become variables.
        low, high = (self.apply(position, value).transpose(1, 2, 0) for value in self.values)
        star = ImageStar.from_bounds(low, high)
        # Keep fixed pixels fixed in the generator matrix.
        star.rounding_radius += self._setting.normalization_error(np.maximum(np.abs(low), np.abs(high)))
        return star

    def verify(self, model, label: Optional[int] = None, *, unsafe=None, config=None,
               samples: int = 10, seed: int = 0) -> PerturbationResult:
        """Does the network keep its answer for every position and color of the patch?

        Args:
            model: As in PathPerturbation.verify.
            label: As in PathPerturbation.verify.
            unsafe: As in PathPerturbation.verify.
            config: As in PathPerturbation.verify.
            samples: How many colors to try first at each position: the two
                ends of `values` and random mixtures of them; 0 for none.
            seed: The seed of the mixtures.

        Returns:
            A PerturbationResult. If its verdict is 'UNKNOWN', `open` names
            the positions without a proof.
        """
        started, done = time.perf_counter(), 0
        question = Question(model, self.apply(self.positions[0], self.values[0]), label, unsafe, config)
        samples = positive_integer("samples", samples, 0)
        rng, shape = np.random.default_rng(seed), (len(self.image),) + self.size

        def answer(verdict, reason, parameter=None, image=None, left=()):
            return PerturbationResult(verdict, reason, parameter, image, left, done, time.perf_counter() - started)

        for position in self.positions if samples else ():
            # The outputs of a ReLU network tend to be worst at corners, so the colors are mixtures of the two
            # ends.
            patches = [self.values[0], self.values[1]] + [rng.choice(self.values, size=shape) for _ in range(samples - 2)]
            images = np.stack([self.apply(position, patch) for patch in patches[:samples]])
            found = question.broken(images)
            if found is not None:
                return answer('SAT', f"a patch at row {position[0]}, column {position[1]} breaks the property",
                              position, images[found])
        left = []
        for position in self.positions:
            done += 1
            if not question.proves(self._star(position)):
                left.append(position)
        if left:
            return answer('UNKNOWN', f"no proof and no counterexample for {len(left)} of {len(self.positions)} "
                          f"positions", left=tuple(left))
        return answer('UNSAT', f"{question.about}, for every one of {len(self.positions)} positions")

    def __repr__(self) -> str:
        c, h, w = self.image.shape
        return (f"Occlusion(image {c}x{h}x{w}, patch {self.size[0]}x{self.size[1]}, "
                f"{len(self.positions)} positions)")
