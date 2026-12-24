"""The two control systems of the examples and of benchmarks/nncs, from the examples of NNV."""

import os
from dataclasses import dataclass

import n2v

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@dataclass(frozen=True)
class Problem:
    """A closed loop with the states it starts from, the unsafe states and the number of steps."""
    system: n2v.nncs.NNCS
    initial: n2v.Box
    unsafe: n2v.HalfSpace
    steps: int
    reference: tuple = ()


def cruise_control(lead_position=(90.0, 110.0), substeps=5):
    """A car follows another one that brakes with 2 m/s^2.

    The state is the position, speed and acceleration of the lead car, then those of the ego car. The network reads
    the speed to hold (30 m/s) and the time gap (1.4 s) as the reference, then the ego speed, the distance and the
    relative speed. It answers with the acceleration it wants every 0.1 s. A distance of at most 10 m plus 1.4 s of
    travel is unsafe.

    This is the plant of NNV's tutorial without its friction term, 0.0001 v^2, which makes that plant nonlinear.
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
