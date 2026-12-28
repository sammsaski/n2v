# How to build an input set

`n2v.reach` starts from a set that holds every input to consider. This guide builds one from bounds for each set type, builds an image set around an image, and says which set `n2v.verify` builds on its own.

## From bounds

Each sound set type has `from_bounds(lb, ub)`, which builds the box $[l, u]$ as a set of that type.

```python
import numpy as np
import torch
import torch.nn as nn

import n2v

lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
for set_type in (n2v.Star, n2v.Zono, n2v.Box, n2v.Hexatope, n2v.Octatope):
    input_set = set_type.from_bounds(lb, ub)
    print(input_set, input_set.contains(np.array([0.5, -0.5])))
```

```text
Star(dim=2, num_generators=2, nConstraints=4) True
Zono(dim=2, n_generators=2) True
Box(dim=2, lb_range=[-1.000, -1.000], ub_range=[1.000, 1.000]) True
Hexatope(dim=2, num_generators=2, nConstraints=4) True
Octatope(dim=2, num_generators=2, nConstraints=4) True
```

Each of these sets holds the whole box. Zono, Hexatope and Octatope round their half-widths outward to make sure of it. `n2v.Box(lb, ub)` is the same as `n2v.Box.from_bounds(lb, ub)`. A set around a point $x_0$ with radius $\epsilon$ in each entry is `n2v.Star.from_bounds(x0 - eps, x0 + eps)`. Clip the bounds with `np.clip` where the inputs have a valid range.

Which set type to pick, and with which method, is the subject of [How to choose a set type and a method](../reachability/choose-a-set-type-and-a-method.md).

## An image with a perturbation

For a rotation, a blur, a change of light or a patch at every position, see [How to verify an image under rotation, blur, light or a patch](../verification/verify-a-perturbed-image.md). This section is about noise.

An image set keeps the layout of the image, which the rules of convolution and pooling layers read. [`n2v.ImageStar`](#n2v.ImageStar)`.from_bounds` takes the two bound images in the layout (height, width, channels). The image here is one of the MNIST test images shipped with the tutorial. The path is relative to the root of the repository.

```python
images = np.load("examples/tutorial/data/mnist_test_samples.npz")["images"]
image = images[7][:, :, None] / 255.0          # (28, 28, 1), values in [0, 1]
epsilon = 2 / 255

image_star = n2v.ImageStar.from_bounds(np.clip(image - epsilon, 0, 1), np.clip(image + epsilon, 0, 1))
print(image_star)
```

```text
ImageStar(height=28, width=28, channels=1, num_generators=784)
```

The image star has one [predicate variable](../../reference/glossary.md#predicate-variable) for each pixel whose two bounds differ. A perturbation of a 4 by 4 patch gives 16:

```python
lb_patch, ub_patch = image.copy(), image.copy()
lb_patch[10:14, 10:14] -= epsilon
ub_patch[10:14, 10:14] += epsilon
patch_star = n2v.ImageStar.from_bounds(np.clip(lb_patch, 0, 1), np.clip(ub_patch, 0, 1))
print(patch_star)
```

```text
ImageStar(height=28, width=28, channels=1, num_generators=16)
```

A PyTorch model takes images channels first, (channels, height, width). An array in that layout goes to (height, width, channels) with `array.transpose(1, 2, 0)`. Flat bounds are taken together with the image shape: `n2v.ImageStar.from_bounds(flat_lb, flat_ub, shape=(28, 28, 1))`. `n2v.ImageZono.from_bounds` builds an image zonotope in the same way.

The image star goes into `n2v.reach` like any other set. The network below is a small convolutional network with random weights:

```python
torch.manual_seed(0)
cnn = nn.Sequential(nn.Conv2d(1, 4, 3, stride=2), nn.ReLU(), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(144, 10))
cnn.eval()

result = n2v.reach(cnn, image_star, "approx")
print(result.record)
```

```text
reach: method 'approx'; input ImageStar, 784 dimensions; run precision float64; weights float32
  ref          rule                  sets in  sets out  seconds
  Conv2d_1     conv2d_star_exact           1         1    0.011
  ReLU_2       relu_star_approx            1         1    0.015
  AvgPool2d_3  avgpool2d_star_exact        1         1    0.003
  Flatten_4    flatten_star_exact          1         1    0.002
  Linear_5     linear_star_exact           1         1    0.003
result: 1 Star, over-approximation at 1 of 5 layers
```

The rules for an image star carry the name of the star rules (`conv2d_star_exact`). The sets stay image stars up to `Flatten` and are flat stars after it, so the result is one `Star`.

## The set that `n2v.verify` builds

[`n2v.verify`](#n2v.verify) takes a specification and builds the input set itself. For each input region of the specification it builds a star over the box of the region and runs its stages `'approx'` and `'exact'` on that star. The star is a flat `Star`, or an `ImageStar` for a network that has a convolution or a pooling layer and an input with the three axes (channels, height, width). With the default `proof_box='outer'` and a network whose input type is float32 or float16, each end of the box is first moved outward to its rounding in that type, where that rounding lies outside the box.

`n2v.verify` reads the shape of the input from an ONNX file, or from the input size of a PyTorch model given as `n2v.NeuralNetwork(model, input_size=(channels, height, width))`, as [How to load a network](load-a-network.md#give-the-input-size) describes. Without the input size it builds a flat star, which does not enter a convolution, and the stage `'approx'` is recorded as unsupported with the message `Star reachability not implemented for layer type: Conv2d`. The extended tutorial [A convolutional network](../../getting-started/extended-tutorials/convolutional-network.md) verifies a convolutional classifier.

## Where to go next

- What each set type is: [Set representations](../../overview/set-representations.md).
- Which layer has a rule for which set type: [Layer support](../../reference/layer-support.md).
- The tutorial builds a star from bounds in [Step 2](../../getting-started/tutorial/step-2-reachable-sets.md) and the extended tutorial [A convolutional network](../../getting-started/extended-tutorials/convolutional-network.md) builds an image star.
