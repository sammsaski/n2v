# A convolutional network

This tutorial verifies the robustness specification of [step 4](../tutorial/step-4-verify-a-specification.md) on a convolutional classifier. The pipeline is the one of the main tutorial, which is to load the network, define the specification and call [`n2v.verify`](#n2v.verify). The one change is the set representation. For a convolutional network, n2v represents the input set as an ImageStar, a star whose center and generators are images, so that the rules of convolution and pooling can work on it.

What you will learn:

- How to verify a specification on a convolutional network with `n2v.verify`.
- What an ImageStar is, and why it is the set representation for convolutional networks.
- How to build an [`n2v.ImageStar`](#n2v.ImageStar) yourself and compute its reach set with [`n2v.reach`](#n2v.reach).

## Run the script

```bash
python examples/tutorial/extended_convolutional_network.py
```

The figure goes to an `outputs/` folder beside the script, or to the folder given with `--save-dir DIR`. The trained model is part of the repository. `examples/tutorial/train_cnn.py` trains it again if you want to, with a download of MNIST.

## The neural network

The classifier has two blocks of a $3 \times 3$ convolution, a ReLU and a $2 \times 2$ average pooling, followed by one linear layer from the $16 \times 7 \times 7$ features to the 10 scores. The script loads it from `mnist.py`, with the same image of a 3 as step 4.

```{literalinclude} ../../../examples/tutorial/extended_convolutional_network.py
:language: python
:start-after: "# [load]"
:end-before: "# [load-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_convolutional_network/output.txt
:language: text
:class: output
:start-after: "== The neural network =="
:end-before: "== The specification =="
```

`input_size` is the shape of one input of the model without the batch axis, in the order of PyTorch, which is (channels, height, width). With it, the printed table also shows the shape of the output of every layer. `n2v.verify` uses it twice. The search for a counterexample shapes each candidate input with it before it runs the model, and the stages `approx` and `exact` build their ImageStar from it.

```{note}
A network loaded from an ONNX file needs no `input_size`, because the file declares the shape of its input.
```

## The specification

The specification is the one of step 4. Its input set is the box of images within the radius 0.01 of the test image, and its unsafe outputs are those where another class scores at least as high as class 3.

```{literalinclude} ../../../examples/tutorial/extended_convolutional_network.py
:language: python
:start-after: "# [specification]"
:end-before: "# [specification-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_convolutional_network/output.txt
:language: text
:class: output
:start-after: "== The specification =="
:end-before: "== Verifying the specification =="
```

## Verifying the specification

The call is the one of step 4.

```{literalinclude} ../../../examples/tutorial/extended_convolutional_network.py
:language: python
:start-after: "# [verify]"
:end-before: "# [verify-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_convolutional_network/output.txt
:language: text
:class: output
:start-after: "== Verifying the specification =="
:end-before: "== A larger radius =="
```

The verdict is `UNSAT`, so every image of the box is classified as 3. The stages are those of step 4. The search found no counterexample, and the `split` stage proved the specification with linear bounds. The approximate method proves it as well, and the rest of this tutorial shows how, step by step.

At the radius 0.02 the search finds a counterexample, and the verdict is `SAT`.

```{literalinclude} ../../../examples/tutorial/extended_convolutional_network.py
:language: python
:start-after: "# [larger]"
:end-before: "# [larger-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_convolutional_network/output.txt
:language: text
:class: output
:start-after: "== A larger radius =="
:end-before: "== The input set of the reach stage =="
```

For the stages `approx` and `exact`, `n2v.verify` builds an ImageStar from the box of the specification. It does so for a network that has a convolution or a pooling layer and whose input has the three axes (channels, height, width). The rest of this tutorial explains this set and looks at the `approx` stage from the inside.

## Why an ImageStar

Steps 2 to 4 represented the input set as a star whose center and basis vectors are flat vectors. A flat vector has no rows, columns and channels, and a convolution or a pooling layer needs them, because it combines each pixel with its neighbors.

The ImageStar (Tran et al., 2020) is the star set for images. It is a star whose center and generators are images of shape (height, width, channels),

$$\Theta = \{\, c + \alpha_1 v_1 + \dots + \alpha_m v_m \;:\; C\alpha \le d \,\},$$

with a center image $c$, generator images $v_1, \dots, v_m$, and the same linear constraints on the predicate variables $\alpha$ as a star. Every point of the set is an image.

This representation is what makes the analysis of a convolutional network efficient. A convolution is a linear operation, so the image of an ImageStar under a convolutional layer is again an ImageStar. Its center is the convolution of the center image, its generators are the convolutions of the generator images without the bias, and its constraints stay as they are. Average pooling works in the same way. n2v therefore maps an ImageStar through such a layer by applying the layer itself to a batch of images, with the same fast operation that the network uses on one image.

A flat star would need the layer written out as one weight matrix, with a row for every output value and a column for every input value. For the first convolution of this network that matrix has $6272 \times 784$ entries, close to five million, to express a layer with 72 weights. The gap widens with the size of the image and the number of channels. Tran et al. introduced the ImageStar for this reason and used it to verify networks of the size of VGG16 and VGG19.

A ReLU layer treats an ImageStar like a star, one value at a time, with the exact and the approximate rule of [step 3](../tutorial/step-3-exact-and-approximate.md).

## Building an ImageStar

`n2v.verify` builds its ImageStar itself. To look at the reach set, the script builds the same kind of set by hand. A specification keeps its bounds flat, here as 784 values, row after row. [`n2v.ImageStar.from_bounds`](#n2v.ImageStar.from_bounds) takes the lower and the upper image as arrays of shape (height, width, channels), so the function `image_star` of the script reshapes them.

```{literalinclude} ../../../examples/tutorial/extended_convolutional_network.py
:language: python
:start-after: "# [image-star]"
:end-before: "# [image-star-end]"
```

```{literalinclude} ../../../examples/tutorial/extended_convolutional_network.py
:language: python
:start-after: "# [input-set]"
:end-before: "# [input-set-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_convolutional_network/output.txt
:language: text
:class: output
:start-after: "== The input set of the reach stage =="
:end-before: "== The reach set =="
```

An ImageStar built from bounds has one predicate variable for each pixel whose two bounds differ, here all 784.

```{note}
The two orders of the axes differ. PyTorch and the `input_size` of the network put the channels first, and an ImageStar puts them last. With one channel both orders list the pixels in the same order, so the flat box of the specification and the ImageStar describe the same images. For an image with several channels, move the channel axis with `np.transpose(image, (1, 2, 0))` before you build the ImageStar. An array left in the order of PyTorch, such as (1, 28, 28), is read as an image of height 1, width 28 and 28 channels.
```

## Computing the reach set

```{literalinclude} ../../../examples/tutorial/extended_convolutional_network.py
:language: python
:start-after: "# [reach]"
:end-before: "# [reach-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_convolutional_network/output.txt
:language: text
:class: output
:start-after: "== The reach set =="
:end-before: "== The property on the reach set =="
```

The call is the one of [step 2](../tutorial/step-2-reachable-sets.md), and the record reads the same way. The input is an ImageStar with 784 dimensions. The two convolutions, the two average poolings, the flatten and the linear layer are affine maps, so they ran exact rules, each with one set in and one set out. The two ReLU layers ran the approximate rule, so the closing line reports an over-approximation at two of the eight layers. The result is one star over the ten class scores.

In the names of the rules, `star` stands for the star and the ImageStar alike. The rules of convolution and pooling take an ImageStar, and the ReLU rules take both.

The run uses the approximate method, as the `approx` stage of `n2v.verify` does. The exact method has a rule for every layer of this network as well, but its ReLU rule splits a star at every unstable neuron. The first ReLU layer alone acts on $8 \times 28 \times 28 = 6272$ values, and 945 of them are unstable at radius 0.01, so the number of stars would grow far beyond what a run can finish.

## The property on the reach set

The output star holds every output of the images of the box, so the specification holds when no output of the star is unsafe. This is the check that the `approx` stage of `n2v.verify` makes. The script repeats it by hand. It reads the range of each score with `bounds()`, as in step 2, and the lowest margins with the function `lowest_margins` of step 4.

```{literalinclude} ../../../examples/tutorial/extended_convolutional_network.py
:language: python
:start-after: "# [check]"
:end-before: "# [check-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_convolutional_network/output.txt
:language: text
:class: output
:start-after: "== The property on the reach set =="
```

```{figure} ../../_generated/tutorial/extended_convolutional_network/output_ranges.svg
:alt: Ten vertical bars, one per class, each spanning the range of the class score. The bar of class 3 is highest, and a dashed line marks its lower end. The bar of class 8 reaches above the dashed line.

The range of each class score over the output star at radius 0.01. The dashed line marks the lowest score of the true class 3. The range of class 8 reaches above it.
```

The ranges of class 3 and class 8 overlap. Over the star, class 3 can score as low as 0.535, and class 8 as high as 0.757. The ranges alone therefore prove nothing. They bound each score on its own, however, and a single output cannot take the lowest score of class 3 and the highest score of class 8 at once, because the two scores move together. The margin $y_3 - y_8$ is a single linear function of the output, and its lower bound over the star is 0.142, above 0. Every margin is above 0, so no output of the star is unsafe. The star holds every output of the box, so every image of the box is classified as 3, which is the `UNSAT` that `n2v.verify` returned.

## Recap

- The pipeline of a convolutional network is the pipeline of steps 1 to 4. Load the network with its `input_size`, define the specification and call `n2v.verify`.
- The set representation changes from the star to the ImageStar, a star whose center and generators are images. A convolution or an average pooling maps it exactly, by acting on these images.
- To compute a reach set yourself, build the input set with `n2v.ImageStar.from_bounds(lower, upper)` from two arrays of shape (height, width, channels).

Related pages:

- [Neural networks](../../overview/neural-networks.md) explains images and their layout.
- [Set representations](../../overview/set-representations.md) defines the star and the ImageStar.
- [Reachability, layer by layer](../../overview/reachability.md) explains the rules of affine layers, ReLU and pooling.
- [How to build an input set](../../how-to/networks-and-specifications/build-an-input-set.md) and [How to read the record of a run](../../how-to/reachability/read-the-record-of-a-run.md) go further.
- In the glossary: [image star](../../reference/glossary.md#image-star), [reachable set](../../reference/glossary.md#reachable-set), [record of the run](../../reference/glossary.md#record-of-the-run), [over-approximation](../../reference/glossary.md#over-approximation).

## References

- Tran, H.D., Bak, S., Xiang, W., Johnson, T.T. "Verification of Deep Convolutional Neural Networks Using ImageStars." *CAV 2020*. [arXiv:2004.05511](https://arxiv.org/abs/2004.05511).
