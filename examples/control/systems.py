"""The control systems of the examples and of benchmarks/nncs, from the examples of NNV."""

import os
from dataclasses import dataclass

import numpy as np

import n2v

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@dataclass(frozen=True)
class Problem:
    """A closed loop with the states it starts from, the unsafe states and the number of steps."""
    system: n2v.nncs.NNCS
    initial: n2v.Box
    unsafe: object                           # a HalfSpace, a list of them, or None
    steps: int
    reference: tuple = ()


def cruise_control(lead_position=(90.0, 110.0), substeps=5, friction=False):
    """A car follows another one that brakes with 2 m/s^2.

    The state is the position, speed and acceleration of the lead car, then those of the ego car. The network reads
    the speed to hold (30 m/s) and the time gap (1.4 s) as the reference, then the ego speed, the distance and the
    relative speed. It answers with the acceleration it wants every 0.1 s. A distance of at most 10 m plus 1.4 s of
    travel is unsafe.

    The plant of NNV's tutorial has a friction term as well, 0.0001 v^2, which makes it nonlinear. `friction`
    puts it in.
    """
    plant = n2v.nncs.LinearODE(
        A=[[0, 1, 0, 0, 0, 0],
           [0, 0, 1, 0, 0, 0],
           [0, 0, -2, 0, 0, 0],
           [0, 0, 0, 0, 1, 0],
           [0, 0, 0, 0, 0, 1],
           [0, 0, 0, 0, 0, -2]],
        B=[[0], [0], [0], [0], [0], [2]],
        c=[0, 0, -4, 0, 0, 0],               # the lead car brakes: a' = -2 a + 2 (-2)
        C=[[0, 0, 0, 0, 1, 0],               # ego speed
           [1, 0, 0, -1, 0, 0],              # distance
           [0, 1, 0, 0, -1, 0]],             # relative speed
        control_period=0.1, substeps=substeps)
    if friction:
        linear = plant

        def cars(x, u):
            slowed = np.array([0, 0, 1e-4 * x[1] ** 2, 0, 0, 1e-4 * x[4] ** 2])
            return linear.A @ x + linear.B @ u + linear.c - slowed
        plant = n2v.nncs.NonlinearODE(cars, 6, 1, C=linear.C, control_period=0.1, substeps=substeps)
    system = n2v.nncs.NNCS(os.path.join(DATA, "cruise_controller.onnx"), plant)
    initial = n2v.Box([lead_position[0], 32.0, 0.0, 10.0, 30.0, 0.0],
                      [lead_position[1], 32.2, 0.0, 11.0, 30.2, 0.0])
    unsafe = n2v.HalfSpace([[1, 0, 0, -1, -1.4, 0]], [10.0])     # distance - 1.4 speed <= 10
    return Problem(system, initial, unsafe, steps=50, reference=(30.0, 1.4))


def inverted_pendulum():
    """An inverted pendulum on a cart, sampled every 0.02 s. The network reads four outputs of the plant.

    The first state, which starts in [-0.1, -0.05], is unsafe at 0.1 and more.
    """
    plant = n2v.nncs.DLinearODE(
        A=[[8.1224602931269285e-01, 1.0272435142773817e-02, 5.3590696686717248e-05, 1.4982425004974324e-16],
           [-2.5283985838458539e-01, 9.0823399653386849e-01, -1.2893003401309780e-03, 1.1623358621211280e-16],
           [-8.0801183595547582e-04, -4.1902404837350915e-03, 9.8780186095290945e-01, -6.5312361288555059e-18],
           [0.0, 0.0, 0.0, 0.0]],
        B=[[-5.5784393716281208e-03], [-7.0216316147799149e-03], [5.1414303440435552e-05], [3.5364165235339385e-19]],
        C=[[-2.4809694795349829e-01, -3.8850437692612921e-01, -1.3487582879104284e+01, -1.7551133900041053e-16],
           [-5.3748455843941434e+00, 5.2387355650977863e-01, 4.2541389835952553e-01, 6.1492719264285159e-16],
           [6.5182768501998012e-01, -1.1225071002580349e+00, 2.3768091544444969e-01, -1.1882380141707830e-17],
           [4.3672395171503142e+00, 3.7002488216777079e+00, 3.6347727737980104e+00, -2.2187112512364770e-15]])
    system = n2v.nncs.NNCS(os.path.join(DATA, "pendulum_controller.onnx"), plant)
    initial = n2v.Box([-0.1, 0.85, 0.0, 0.0], [-0.05, 0.9, 0.0, 0.0])
    unsafe = n2v.HalfSpace([[-1, 0, 0, 0]], [-0.1])              # state 1 >= 0.1
    return Problem(system, initial, unsafe, steps=30)


def single_pendulum(substeps=10):
    """A pendulum that stands on its foot, with a torque at the foot. The state is its angle and its angular speed.

    An angle of 1.22 and more or of 0.55 and less is unsafe.
    """
    length, mass, gravity = 0.5, 0.5, 1.0

    def pendulum(x, u):
        return [x[1], gravity / length * np.sin(x[0]) + u[0] / (mass * length ** 2)]

    plant = n2v.nncs.NonlinearODE(pendulum, 2, 1, control_period=0.05, substeps=substeps)
    system = n2v.nncs.NNCS(os.path.join(DATA, "single_pendulum_controller.onnx"), plant)
    unsafe = [n2v.HalfSpace([[-1, 0]], [-1.22]), n2v.HalfSpace([[1, 0]], [0.55])]
    return Problem(system, n2v.Box([1.0, 0.0], [1.2, 0.2]), unsafe, steps=20)


def mountain_car():
    """A car in a valley that is too weak to drive straight up. The state is its position and its speed."""
    def car(x, u):
        return [x[0] + 0.1 * x[1], x[1] + 0.1 * (0.015 * u[0] - 0.025 * np.cos(3 * x[0]))]

    system = n2v.nncs.NNCS(os.path.join(DATA, "mountain_car_controller.onnx"), n2v.nncs.DNonlinearODE(car, 2, 1))
    return Problem(system, n2v.Box([-0.5, 0.0], [-0.49, 0.0]), None, steps=10)


def sherlock(number, substeps=10):
    """One of the first four benchmarks of the tool Sherlock, polynomial plants with a controller of 50 to 150
    neurons."""
    dynamics, period, steps, lower, upper = {
        1: (lambda x, u: [x[1] - x[0] ** 3, u[0]], 0.2, 30, [0.5, 0.5], [0.9, 0.9]),
        2: (lambda x, u: [x[1], u[0] * x[1] ** 2 - x[0]], 0.2, 50, [0.7, 0.4], [0.75, 0.45]),
        3: (lambda x, u: [-x[0] * (0.1 + (x[0] + x[1]) ** 2), (u[0] + x[0]) * (0.1 + (x[0] + x[1]) ** 2)],
            0.1, 25, [0.8, 0.4], [0.9, 0.5]),
        4: (lambda x, u: [x[1] + 0.5 * x[2] ** 2, x[2], u[0]], 0.2, 20, [0.35, 0.25, 0.35], [0.45, 0.35, 0.45]),
    }[number]
    plant = n2v.nncs.NonlinearODE(dynamics, len(lower), 1, control_period=period, substeps=substeps)
    system = n2v.nncs.NNCS(os.path.join(DATA, f"sherlock_{number}_controller.onnx"), plant)
    return Problem(system, n2v.Box(lower, upper), None, steps=steps)
