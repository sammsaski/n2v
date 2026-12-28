"""Extended tutorial: your own network and your own specification.

The steps for a network from any domain, on an example that is no image classifier: a cruise controller. The network maps
the gap to the car in front (m), the speed of the own car (m/s) and the speed of the car in front (m/s) to an
acceleration (m/s^2). The script trains it in a few seconds, asks which rules n2v has for it, states three requirements in
physical units and reads the verdicts. It ends with a layer that has no rule and a controller that n2v can only call.

Run:
    python examples/tutorial/extended_own_network.py
"""

import argparse

import numpy as np
import torch
import torch.nn as nn

import n2v


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n=== {text} ===")


def expert(state):
    """The law the network learns: keep a gap of 5 m plus 1.5 s of driving, with accelerations from -5 to 2 m/s^2."""
    gap, own, front = state.T
    return torch.clamp(0.1 * (gap - 5.0 - 1.5 * own) + 0.4 * (front - own), -5.0, 2.0).unsqueeze(1)


# [network]
class Controller(nn.Module):
    """Three inputs in physical units, two hidden layers of 16 ReLU neurons, one output."""

    def __init__(self):
        super().__init__()
        # The scaling of the inputs is part of the network, so a specification can
        # use meters and meters per second.
        self.scale = nn.Linear(3, 3)
        with torch.no_grad():
            self.scale.weight.copy_(torch.diag(torch.tensor([1 / 50, 1 / 20, 1 / 20])))
            self.scale.bias.copy_(torch.tensor([-1.0, -1.0, -1.0]))
        self.scale.requires_grad_(False)
        self.layers = nn.Sequential(nn.Linear(3, 16), nn.ReLU(),
                                    nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, state):
        return self.layers(self.scale(state))
# [network-end]


def train():
    """Fit the controller to the expert on random states: gaps of 5 to 100 m, speeds of 5 to 35 m/s."""
    torch.manual_seed(0)
    low, high = torch.tensor([5.0, 5.0, 5.0]), torch.tensor([100.0, 35.0, 35.0])
    model = Controller()
    optimizer = torch.optim.Adam(model.layers.parameters(), lr=3e-3)
    for step in range(3000):
        state = low + (high - low) * torch.rand(256, 3)
        loss = ((model(state) - expert(state)) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"mean squared error after training: {loss.item():.3f}")
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Verify a network of your own, on the example of a cruise controller.")
    parser.add_argument("--save-dir", default=None,
                        help="accepted so that docs/regenerate.py can run every script alike; this script draws nothing")
    parser.parse_args()

    heading("the network")
    model = train()

    heading("which rules n2v has for it")
    # [support]
    print(n2v.check_support(model, method="exact"))
    # [support-end]

    heading("a requirement that holds")
    # [close]
    # The gap is 10 to 15 m, the own car drives 20 to 25 m/s and the car in front 10 to 15 m/s.
    low, high = np.array([10.0, 20.0, 10.0]), np.array([15.0, 25.0, 15.0])
    # Unsafe: an acceleration of -2 or more. A HalfSpace holds the outputs y with
    # G y <= g, so the row is -y <= 2.
    weak_braking = n2v.HalfSpace(np.array([[-1.0]]), np.array([2.0]))
    close = n2v.Spec.from_box(low, high, weak_braking)
    print(n2v.verify(model, close))
    # [close-end]

    heading("a requirement that fails")
    # [far]
    # With a gap of 60 m or more and similar speeds, the car should not brake.
    # Unsafe: an acceleration of 0 or less.
    braking = n2v.HalfSpace(np.array([[1.0]]), np.array([0.0]))
    far_low, far_high = np.array([60.0, 20.0, 20.0]), np.array([100.0, 25.0, 25.0])
    far = n2v.Spec.from_box(far_low, far_high, braking)
    result = n2v.verify(model, far)
    print(result)
    gap, own, front = result.counterexample.x.ravel()
    print(f"gap {gap:.1f} m, own speed {own:.1f} m/s, front {front:.1f} m/s: "
          f"acceleration {result.counterexample.y.ravel()[0]:.2f} m/s^2")
    # [far-end]

    heading("a requirement that needs the exact method")
    # [limits]
    # On every state of the training range, the acceleration stays between -5.5 and
    # 2.5 m/s^2. The unsafe outputs are those of one half-space or the other.
    too_high = n2v.HalfSpace(np.array([[-1.0]]), np.array([-2.5]))
    too_low = n2v.HalfSpace(np.array([[1.0]]), np.array([-5.5]))
    all_low, all_high = np.array([5.0, 5.0, 5.0]), np.array([100.0, 35.0, 35.0])
    all_states = n2v.Spec.from_box(all_low, all_high, [too_high, too_low])
    print(n2v.verify(model, all_states))
    print(n2v.verify(model, all_states, methods=("falsify", "approx", "exact")))
    # [limits-end]

    heading("a layer without a rule")
    # [refused]
    smooth = nn.Sequential(nn.Linear(3, 8), nn.Softplus(), nn.Linear(8, 1)).eval()
    print(n2v.check_support(smooth, method="approx"))
    # [refused-end]

    heading("a controller that n2v can only call")

    # [call]
    def controller(states):
        """Any program that maps an array of inputs, one per row, to an array of outputs."""
        return expert(torch.as_tensor(states, dtype=torch.float32)).numpy()

    config = n2v.ConformalReachConfig(surrogate="naive", seed=0)
    box = n2v.conformal_reach(controller, n2v.Box(low, high), config=config)
    lower, upper = box.bounds()
    print(f"acceleration from {lower[0]:.2f} to {upper[0]:.2f}, "
          f"coverage {box.coverage}, confidence {box.confidence:.4f}")
    # [call-end]

if __name__ == "__main__":
    main()
