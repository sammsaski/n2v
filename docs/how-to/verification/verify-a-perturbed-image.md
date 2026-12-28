# How to verify an image under rotation, blur, light or a patch

A box around an image lets every pixel move on its own. Many changes of a real image are larger than that but less free: a rotation by one degree moves the pixels together, by one number. [`n2v.perturbations`](#n2v.perturbations.Rotation) verifies a network for every value of that number.

## Verify every angle

The image is one of the MNIST test images shipped with the tutorial, and the network its convolutional classifier. The paths are relative to the root of the repository.

```python
import sys

import numpy as np

import n2v

sys.path.insert(0, "examples/tutorial")
from mnist import load_cnn_model

net = load_cnn_model()
image = np.load("examples/tutorial/data/mnist_test_samples.npz")["images"][7][None] / 255   # (1, 28, 28)

rotation = n2v.perturbations.Rotation(image, (-10, 10))
print(rotation.verify(net, label=7))
```

```text
UNSAT: every perturbed image is of class 7, for every value from -10 to 10 degrees (4 sets, 1.05 s)
```

This is a proof for every angle between -10 and 10 degrees, not only for some of them. The image goes in as the network takes it: (channels, height, width).

## The perturbations

| Class | Parameter | Meaning |
|---|---|---|
| [`Rotation`](#n2v.perturbations.Rotation) | degrees | turned about the center, counterclockwise |
| [`Translation`](#n2v.perturbations.Translation) | pixels | moved, by default to the right |
| [`Scaling`](#n2v.perturbations.Scaling) | factor | enlarged about the center |
| [`GaussianBlur`](#n2v.perturbations.GaussianBlur) | sigma | blurred evenly; 0 is no blur |
| [`MotionBlur`](#n2v.perturbations.MotionBlur) | strength | blurred along a line, as by a moving camera |
| [`Brightness`](#n2v.perturbations.Brightness) | number added | lighter or darker |
| [`Contrast`](#n2v.perturbations.Contrast) | factor | farther from the mean gray or nearer to it |
| [`Gamma`](#n2v.perturbations.Gamma) | exponent | each pixel to that power |
| [`Haze`](#n2v.perturbations.Haze) | density | mixed with one color |
| [`Blend`](#n2v.perturbations.Blend) | strength | mixed with a second image of your own |
| [`Occlusion`](#n2v.perturbations.Occlusion) | position | a patch of any color, at every position |

`Blend` covers every change whose full strength you can compute: rain, a shadow, a watermark. Give it the changed image, and it verifies every strength from 0 to 1.

All of them take two more settings:

- `clip` is the range of a pixel, $(0, 1)$ by default. A pixel that would leave it is set to its end, as an image library does. For pixels from 0 to 255 pass `clip=(0, 255)`.
- `normalize=(mean, std)` is for a network that was trained on `(image - mean) / std`. The perturbation acts on the image, and the normalization follows.

## Read the answer

`verify` returns a [`PerturbationResult`](#n2v.perturbations.PerturbationResult).

- `UNSAT`: the property holds for every value of the parameter.
- `SAT`: `answer.parameter` is a value that breaks it, and `answer.image` the perturbed image.
- `UNKNOWN`: `answer.open` lists the parts of the range that are neither proved nor refuted. Everything else in the range is proved.

In place of `label`, `unsafe` takes the outputs that must not occur, as [`n2v.Spec.from_box`](#n2v.Spec.from_box) does.

To look at a perturbed image, use `rotation.apply(5)`.

## When the answer is UNKNOWN or slow

- `verify` cuts the range into pieces and halves each piece that it cannot prove, until `max_pieces` sets have gone through the network. Raise it to go on.
- An open part next to a value that breaks the property cannot be closed. Look at the network's scores at its ends.
- A patch has one variable per pixel and color channel. Small patches are quick, and `stride` skips positions. With a stride above 1 the proof covers the positions of the grid only.

## Use the sets

`sets(pieces)` returns the image stars, for `n2v.reach` with settings of your own:

```python
star = n2v.perturbations.Rotation(image, (0, 1)).sets()[0]
print(star)
lb, ub = n2v.reach(net, star, "approx")[0].bounds()
```

The first variable of the star is the angle, from -1 at the low end to 1 at the high end. The others are the errors of single pixels.

`Blend`, `Haze` and `MotionBlur` have no such errors, since the perturbed images lie on a line. The exact method then decides the property of a ReLU network for certain.

## What the proof covers

The perturbed image is the one that the formulas of the class give in real arithmetic, with bilinear interpolation for the motions. An image library that uses another interpolation or rounds the pixels to 8 bits computes a slightly different image, and the proof does not speak about that one.

## See also

- [Specifications](../../overview/specifications.md) explains how the sets are built.
- [How to build an input set](../networks-and-specifications/build-an-input-set.md) for noise in every pixel.
- [examples/perturbations/rotate_blur_occlude.py](https://github.com/sammsaski/n2v/blob/main/examples/perturbations/rotate_blur_occlude.py) runs ten perturbations and draws the images.
