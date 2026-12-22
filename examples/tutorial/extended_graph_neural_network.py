"""Extended tutorial: a graph neural network.

The network is a graph neural network with three GINE layers that predicts the power flow of the IEEE 24-bus
system. The nodes of its graph are the buses of the grid and the edges are the transmission lines. The pipeline is
the one of steps 1 to 4 of the tutorial: load the network, define the specification and verify it. The network is an
n2v.nn.GraphNeuralNetwork, and the set that represents its inputs is a GraphStar, a star whose center and generators
are node feature matrices. The specification asks that the predicted voltage magnitude of every load bus stays in
its safe range while the power injections of all buses vary. The second half of the script builds the input set by
hand and looks at its reach set.

Run: python extended_graph_neural_network.py [--save-dir DIR]
The figure goes to DIR, or to outputs/ beside this script.
"""

import argparse
import os

import matplotlib.colors
import numpy as np

import n2v
from n2v.nn import GraphNeuralNetwork
from n2v.utils import load_gnn_mat
from plotting import COLORS, new_axes, save

CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "ieee24_power_flow_gine.mat")
ACTIVE_POWER, REACTIVE_POWER, VOLTAGE, BUS_TYPE = 0, 1, 2, 3   # the columns of the node features
V_MIN, V_MAX = 0.95, 1.05   # the safe range of the voltage magnitude, per unit
RADIUS = 0.001              # L-infinity radius around the two power features, in normalized units


def section(title):
    """Print the title of a part of the output."""
    print(f"\n== {title} ==")


# [specification-function]
def voltage_specification(features, load_buses, radius, voltage_scale):
    """The input box and the safe output box of the voltage specification.

    The active and the reactive power of every bus vary by `radius` around `features`, and the other features stay
    fixed. The voltage of each load bus must stay in [V_MIN, V_MAX] per unit, which is divided by `voltage_scale`
    because the model predicts normalized values. An infinite bound leaves an output free.
    """
    input_lb, input_ub = features.copy(), features.copy()
    for column in (ACTIVE_POWER, REACTIVE_POWER):
        input_lb[:, column] -= radius
        input_ub[:, column] += radius
    output_lb = np.full(features.shape, -np.inf)
    output_ub = np.full(features.shape, np.inf)
    output_lb[load_buses, VOLTAGE] = V_MIN / voltage_scale
    output_ub[load_buses, VOLTAGE] = V_MAX / voltage_scale
    return input_lb, input_ub, output_lb, output_ub
# [specification-function-end]


# [voltage-ranges]
def voltage_ranges(reached, load_buses, voltage_scale):
    """The lowest and the highest voltage of each load bus over a reach result, per unit.

    A reach result returns its bounds as flat vectors, and `output_shape` is (nodes, features).
    """
    low, high = (bound.reshape(reached.output_shape) for bound in reached.bounds())
    return low[load_buses, VOLTAGE] * voltage_scale, high[load_buses, VOLTAGE] * voltage_scale
# [voltage-ranges-end]


def draw_voltages(ranges, load_buses, save_dir):
    """The range of the voltage of each load bus over the reach set of each radius, with the safe range."""
    fig, ax = new_axes(xlabel="load bus", ylabel="voltage magnitude (per unit)", figsize=(6.8, 3.9))
    ax.axhspan(V_MIN, V_MAX, color="#e9f3ea", zorder=0, label=f"safe range [{V_MIN}, {V_MAX}]")
    for limit in (V_MIN, V_MAX):
        ax.axhline(limit, color=COLORS["unsafe"], linewidth=1.0, linestyle="--")
    positions = np.arange(len(load_buses))
    light_orange = [channel + (1 - channel) * 0.65 for channel in matplotlib.colors.to_rgb(COLORS["approx"])]
    for radius, color in zip(sorted(ranges, reverse=True), (light_orange, COLORS["approx"])):
        low, high = ranges[radius]
        ax.bar(positions, high - low, bottom=low, width=0.55, color=color, edgecolor=COLORS["approx"],
               linewidth=1.0, label=f"range of the voltage (approx method, radius {radius:g})")
    ax.set_xticks(positions, [str(bus) for bus in load_buses])
    ax.set_ylim(min(low.min() for low, _ in ranges.values()) - 0.01, V_MAX + 0.01)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False)
    return save(fig, save_dir, "voltage_ranges.svg")


def main():
    parser = argparse.ArgumentParser(description="Extended tutorial: a graph neural network.")
    parser.add_argument("--save-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                        help="folder for the figure")
    save_dir = parser.parse_args().save_dir

    section("The neural network")
    # [load]
    checkpoint = load_gnn_mat(CHECKPOINT)
    net = GraphNeuralNetwork.from_model(checkpoint)
    print(net)
    # [load-end]

    section("The graph and one input")
    # [input]
    features = checkpoint.X_test[0]
    voltage_scale = checkpoint.norm_stats.Y_max[VOLTAGE]
    bus_type = np.rint(features[:, BUS_TYPE] * checkpoint.norm_stats.X_max[BUS_TYPE])
    load_buses = np.flatnonzero(bus_type == 1)
    prediction = net.evaluate(features)
    print(f"{features.shape[0]} buses with {features.shape[1]} features each, {net.edge_index.shape[1]} edges")
    print("load buses:", " ".join(str(bus) for bus in load_buses))
    voltages = prediction[load_buses, VOLTAGE] * voltage_scale
    print(f"predicted voltage of the load buses between {voltages.min():.4f} and {voltages.max():.4f} per unit")
    # [input-end]

    section("Verifying the specification")
    # [verify]
    input_lb, input_ub, output_lb, output_ub = voltage_specification(features, load_buses, RADIUS, voltage_scale)
    result = net.verify(input_lb, input_ub, output_lb, output_ub)
    print(result)
    # [verify-end]

    section("A larger radius")
    # [larger]
    larger = net.verify(*voltage_specification(features, load_buses, 0.01, voltage_scale))
    print(larger)
    output = larger.counterexample.y.reshape(prediction.shape)
    voltages = output[load_buses, VOLTAGE] * voltage_scale
    worst = int(np.argmin(voltages))
    print(f"At the counterexample, the voltage of bus {load_buses[worst]} is {voltages[worst]:.4f} per unit.")
    # [larger-end]

    section("The input set of the reach")
    # [input-set]
    input_set = n2v.GraphStar.from_bounds(input_lb, input_ub)
    print(input_set)
    # [input-set-end]

    section("The reach set")
    # [reach]
    reached = net.reach(input_set)
    print(reached.record)
    print(reached)
    # [reach-end]

    section("The specification on the reach set")
    # [check]
    low, high = voltage_ranges(reached, load_buses, voltage_scale)
    for bus, lowest, highest in zip(load_buses, low, high):
        print(f"bus {bus:2d}: voltage in [{lowest:.4f}, {highest:.4f}] per unit")
    print("every range inside the safe range:", bool(np.all((low > V_MIN) & (high < V_MAX))))
    # [check-end]

    section("The reach set of one node")
    # [subgraph]
    bus = int(load_buses[0])
    local = net.reach_subgraph(input_set, [bus])[0]
    local_low, local_high = local.target_bounds()
    print(f"bus {bus}: subgraph of {local.n_sub_nodes} of {features.shape[0]} nodes")
    print(f"voltage in [{local_low[VOLTAGE] * voltage_scale:.4f}, {local_high[VOLTAGE] * voltage_scale:.4f}] per unit")
    # [subgraph-end]

    wide_lb, wide_ub, _, _ = voltage_specification(features, load_buses, 0.01, voltage_scale)
    wide = net.reach(n2v.GraphStar.from_bounds(wide_lb, wide_ub))
    draw_voltages({RADIUS: (low, high), 0.01: voltage_ranges(wide, load_buses, voltage_scale)}, load_buses, save_dir)


if __name__ == "__main__":
    main()
