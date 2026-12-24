# Controllers

Both networks come from the examples of [NNV](https://github.com/verivital/nnv), under `code/nnv/examples/Tutorial/NNCS`, and hold the same float64 weights in ONNX form.

| File | Origin in NNV | Network |
|---|---|---|
| `cruise_controller.onnx` | `ACC/Verification/controller_5_20.mat` | 5 inputs, 5 hidden layers of 20 ReLU neurons, 1 output |
| `pendulum_controller.onnx` | `InvertedPendulum/controller.mat` | 4 inputs, 1 hidden layer of 10 ReLU neurons, 1 output |
