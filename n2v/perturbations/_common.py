"""What the perturbations share: reading the image, the network and the property."""

import numbers
from typing import List, Optional, Tuple

import numpy as np
import torch

import n2v.nn.reach as _reach
from n2v.nn.neural_network import NeuralNetwork
from n2v.sets import HalfSpace, ImageStar, ImageZono
from n2v.specs.types import in_unsafe_region, unsafe_groups
from n2v.utils.verify_specification import verify_specification

# The images of a perturbation are computed in float64 with fewer than a
# thousand operations per pixel. This share of the largest number that occurs
# covers their rounding many times over.
ROUNDING = 1e-11


def as_image(image, name: str = "image") -> np.ndarray:
    """The image as float64 (channels, height, width)."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.array(image, dtype=np.float64)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim == 2:
        image = image[None]
    if image.ndim != 3:
        raise ValueError(f"{name} must be one image (channels, height, width), got shape {image.shape}")
    if image.shape[2] in (1, 3) and image.shape[0] > 4:
        raise ValueError(f"{name} must be given channels first, (channels, height, width), as PyTorch takes it. "
                         f"Shape {image.shape} looks like channels last: use image.transpose(2, 0, 1)")
    if image.size == 0 or not np.all(np.isfinite(image)):
        raise ValueError(f"{name} must have pixels, all of them finite numbers")
    return image


class Setting:
    """The image with its limits and the normalization that follows the perturbation."""

    def __init__(self, image, clip, normalize) -> None:
        self.image = as_image(image)
        if clip is not None:
            low, high = (float(v) for v in clip)
            if not low < high:
                raise ValueError(f"clip must be (low, high) with low < high, got {clip!r}")
            if self.image.min() < low or self.image.max() > high:
                raise ValueError(f"The pixels lie in [{self.image.min():g}, {self.image.max():g}], outside clip="
                                 f"({low:g}, {high:g}). Scale the image, or pass the range of its pixels or None as clip")
            clip = (low, high)
        self.clip = clip
        channels = len(self.image)
        self.mean, self.std = np.zeros((channels, 1, 1)), np.ones((channels, 1, 1))
        if normalize is not None:
            mean, std = normalize
            self.mean = np.broadcast_to(np.asarray(mean, dtype=np.float64).reshape(-1, 1, 1), (channels, 1, 1))
            self.std = np.broadcast_to(np.asarray(std, dtype=np.float64).reshape(-1, 1, 1), (channels, 1, 1))
            if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(self.std)) and np.all(self.std > 0)):
                raise ValueError("normalize must be (mean, std) with finite means and positive deviations")

    def normalized(self, images: np.ndarray) -> np.ndarray:
        """The images as the network takes them."""
        return (images - self.mean) / self.std

    def normalization_error(self, magnitude):
        """Roundoff in normalized coordinates, including fixed pixels.

        A subnormal difference of binary64 operands is exact. Division
        can underflow, so include an absolute term even at a rounded zero.
        """
        if not np.all(np.isfinite(magnitude)):
            raise ValueError("normalized image outside float64 range")
        if np.all(self.mean == 0) and np.all(self.std == 1):
            return 0.
        fp = np.finfo(np.float64)
        return 8 * fp.eps * magnitude + 8 * fp.smallest_subnormal


class Question:
    """A network and the outputs that must not occur."""

    def __init__(self, model, image: np.ndarray, label: Optional[int], unsafe, config) -> None:
        self.network = model if isinstance(model, NeuralNetwork) else (
            NeuralNetwork.from_onnx(model) if isinstance(model, str) else NeuralNetwork(model))
        self.config = config
        if (label is None) == (unsafe is None):
            raise ValueError("Give either label, the class that must stay, or unsafe, the outputs that must not occur")
        outputs = self.outputs(image[None]).shape[1]
        self.about = "no perturbed image has an unsafe output"
        if label is not None:
            if not isinstance(label, numbers.Integral) or not 0 <= label < outputs:
                raise ValueError(f"label must be a class from 0 to {outputs - 1}, got {label!r}")
            # NumPy treats a Boolean index as a mask, even though Python
            # accepts it as an integral class number.
            label = int(label)
            unsafe = []
            for other in range(outputs):
                if other != label:
                    # Class `other` wins where y[label] - y[other] <= 0. A tie counts as unsafe.
                    row = np.zeros((1, outputs))
                    row[0, label], row[0, other] = 1.0, -1.0
                    unsafe.append(HalfSpace(row, np.zeros((1, 1))))
            self.about = f"every perturbed image is of class {label}"
        self.groups = unsafe_groups(unsafe)
        if self.groups[0][0].dim != outputs:
            raise ValueError(f"The network has {outputs} outputs, and the unsafe set is over {self.groups[0][0].dim}")
        self.spec = [{'Hg': list(group)} for group in self.groups]

    def outputs(self, images: np.ndarray) -> np.ndarray:
        """The outputs of the network, computed in its own number type."""
        model = self.network.model
        kind = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float64)
        with torch.no_grad():
            found = model(torch.as_tensor(images, dtype=kind))
        return found.reshape(len(images), -1).double().cpu().numpy()

    def broken(self, images: np.ndarray) -> Optional[int]:
        """The index of the first image whose output, computed for that image alone, is unsafe.

        The images run together to be fast, which can change the last bits of an output. An image that seems
        unsafe there is therefore run once more alone, and strict rows are read as strict. If the run alone
        does not confirm it, the next image is tried.
        """
        y = self.outputs(images).T
        unsafe = np.ones(len(images), dtype=bool)
        for group in self.groups:
            unsafe &= np.any([np.all(space.G @ y <= space.g, axis=0) for space in group], axis=0)
        return next((int(i) for i in np.flatnonzero(unsafe)
                     if in_unsafe_region(self.outputs(images[i:i + 1]), self.groups)), None)

    def proves(self, star, programs: bool = True) -> bool:
        """Whether no output of the set is unsafe, without linear programs on the output if `programs` is False."""
        sets = _reach.reach(self.network, star, 'approx', config=self.config)
        return (all(self._separated(out) for out in sets)
                or programs and verify_specification(sets, self.spec).verdict == 'UNSAT')

    def _separated(self, out) -> bool:
        """Whether for one group no HalfSpace of it is met, by the quick estimate of each row."""
        # Match PyTorch replay and verify_specification (CHW). Direct
        # to_star() on a spatial set would read the rows in HWC order.
        if isinstance(out, ImageStar):
            out = out.flatten_to_star()
        elif isinstance(out, ImageZono):
            out = out.flatten_to_zono().to_star()
        else:
            out = out.to_star()
        return any(all(np.any(out.affine_map(space.G).estimate_bounds()[0] > space.g.reshape(-1)) for space in group)
                   for group in self.groups)


def positive_integer(name: str, value, least: int = 1) -> int:
    """The value as an int, or an error that names the argument."""
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < least:
        raise ValueError(f"{name} must be an integer of at least {least}, got {value!r}")
    return int(value)


def joined(parts: List[Tuple[float, float]]) -> Tuple[Tuple[float, float], ...]:
    """Intervals in order, with those that touch made one."""
    found: List[Tuple[float, float]] = []
    for low, high in sorted(parts):
        if found and found[-1][1] >= low:
            found[-1] = (found[-1][0], max(high, found[-1][1]))
        else:
            found.append((low, high))
    return tuple(found)
