# Controllers

The networks come from the examples of [NNV](https://github.com/verivital/nnv), under `code/nnv/examples`, and hold the same float64 weights in ONNX form.

| File | Origin in NNV | Network |
|---|---|---|
| `cruise_controller.onnx` | `Tutorial/NNCS/ACC/Verification/controller_5_20.mat` | 5 inputs, 5 hidden layers of 20 ReLU neurons, 1 output |
| `pendulum_controller.onnx` | `Tutorial/NNCS/InvertedPendulum/controller.mat` | 4 inputs, 1 hidden layer of 10 ReLU neurons, 1 output |
| `single_pendulum_controller.onnx` | `NNCS/Single_Pendulum/controller_single_pendulum.mat` | 2 inputs, 2 hidden layers of 25 ReLU neurons, 1 output |
| `mountain_car_controller.onnx` | `NNCS/Verisig-MountainCar/Chelsea-MountainCar/MountainCar_ReluController.mat` | 2 inputs, 2 hidden layers of 16 ReLU neurons, 1 output |
| `sherlock_1_controller.onnx` to `sherlock_4_controller.onnx` | `NNCS/Sherlock-Benchmarks/Benchmark 1/controller.mat` to `Benchmark 4` | 1 or 2 hidden layers of 50 or 100 ReLU neurons, then a few small layers that limit the control, 1 output |
