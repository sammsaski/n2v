# Control systems

A network that steers a car or a pendulum acts again and again on a system that it changes itself. Its property is about the states of that system over time, and not about one output. This chapter explains how n2v computes the reachable states of such a loop.

## The closed loop

A **plant** has a state $x$ and shows an output $y = Cx$. A **controller**, the network $f$, reads the output at the samples $t_k = kh$, where $h$ is the **control period**, and its answer is held until the next sample:

$$
u_k = f(r, y_k), \qquad x'(t) = A\,x(t) + B\,u_k + c \quad \text{for } t_k \le t \le t_{k+1}.
$$

Here $r$ is a reference, such as a speed to hold. A plant in discrete time has $x_{k+1} = Ax_k + Bu_k + c$ instead. The question is whether a state that starts in the initial set $X_0$ can enter the unsafe set $U$ within $K$ steps.

## One step at the samples

Let a star $\Theta$ hold the states at the sample $k$. The rules of the chapter [Reachability, layer by layer](reachability.md) give a star for the controls. The states at the next sample follow from the solution of the differential equation, which is affine in $x_k$ and $u_k$:

$$
x_{k+1} = e^{Ah} x_k + \int_0^h e^{As}\,ds\,(B u_k + c).
$$

The state and the control depend on each other, and the next set must keep that. Take a plant $x_{k+1} = x_k + u_k$ with the controller $u = -x$ and the states $[-1, 1]$. The next state is always 0. The sum of the two sets taken on their own is $[-2, 2]$.

n2v keeps the dependence through the predicate variables of the star. A rule of a layer leaves the variables of its input in place and adds its own. One value $\alpha$ of the variables therefore gives both a state and its own control, and the pairs form one star

$$
\left\{ \begin{pmatrix} x \ u \end{pmatrix} = \begin{pmatrix} c_x \ c_u \end{pmatrix} + \begin{pmatrix} V_x \ V_u \end{pmatrix} \alpha \ :\ C\alpha \le d \right\}.
$$

The next set is an affine map of this star, so no error is added. On the cruise control of the examples the margin to the safe distance has a width of 20.3 m after 50 steps. If the states are replaced by their box after every step, it is 29.5 m.

A few rules write their output over new variables. n2v notices that, and pairs every state with every control. This holds the true pairs and is wider.

## Between the samples

A set at the samples says nothing about the time between them, where a trajectory can enter the unsafe set and leave again. For a [`LinearODE`](#n2v.nncs.LinearODE) n2v divides each control period into `substeps` parts of length $\delta$ and computes the set at the end of each part directly from the star of the pairs.

Within a part, a trajectory stays near the straight line between its two ends. Its distance from that line is at most $\delta^2/8$ times the largest second derivative on the part, in every entry. The second derivative is $x'' = A(Ax + Bu + c)$, which n2v bounds over the star at the start of the part. It solves $v' = Av$, so it grows by a factor of at most $e^{|A|\delta}$ within the part. All states of the part therefore lie in the convex hull of the two sets, widened by that error. Twice as many substeps make the error four times smaller.

## Nonlinear dynamics

A [`NonlinearODE`](#n2v.nncs.NonlinearODE) has $x' = f(x, u)$ with a Python function $f$, and the step above needs a linear one. n2v uses conservative linearization, a method of [Reachability analysis of nonlinear systems with uncertain parameters using conservative linearization](https://doi.org/10.1109/CDC.2008.4738704) by Althoff, Stursberg and Buss (CDC 2008). For each of the `substeps` parts of a control period it does the following.

1. **Find a box that no trajectory leaves during the part.** If all states at the start plus $[0, \delta]\, f(B, u)$ lie in a box $B$, then every trajectory stays in $B$ for the time $\delta$. n2v widens a first guess until this holds, and stops with an error when it never does.
2. **Linearize at the middle of the box.** With $z = (x, u)$ and the middle $m$, Taylor's theorem gives $f(z) = f(m) + f'(m)(z - m) + \tfrac{1}{2}(z - m)^\top f''(\xi)(z - m)$ for some point $\xi$ of the box. The last term is bounded with a range of the second derivatives over the box.
3. **Step the linear part exactly and add the error.** The linear part acts on the star of the pairs, so the state and the control stay linked. The error is bounded by $w$ in every entry and adds at most $\int_0^\delta e^{|A|s} w\,ds$ to the state, where $A$ is the part of $f'(m)$ that belongs to the state.

The errors of the parts are carried along, and enter the star at the end of the control period as one new variable per state. A [`DNonlinearODE`](#n2v.nncs.DNonlinearODE) takes steps 2 and 3 once per step, without a box to find and without the exponential.

The derivatives come from the function itself. n2v calls it with interval numbers that carry their first and second derivatives. This is why the function has to be written with the operations of the guide, and why the user gives no derivative.

The error grows with the square of the size of the set. A set of half the width has a quarter of the error, so cutting the initial set helps more than any setting.

## Rounding

The matrix exponential has no exact value in float64. n2v computes it with an error bound for every entry, and adds the effect of that bound to the set. The sets hold every state of the plant as it is given, with its float64 matrices and with the network in real arithmetic. For a nonlinear plant every interval operation rounds outward, and the functions of numpy, such as `np.sin`, are taken to have a relative error of at most $2^{-50}$.

## What a result means

- `UNSAT` is a proof for all trajectories from the initial set over the given number of steps, at the samples for a plant in discrete time and at every time for one in continuous time. It says nothing about later times.
- `SAT` comes from a simulation in floating-point arithmetic, with the network evaluated in its own number type. The trajectory is attached, so that it can be replayed.
- `UNKNOWN` means that the sets touch the unsafe set. The sets of the approximate method hold more than the reachable states, so this shows nothing about the system.
- A result is about the model of the plant. A real plant differs from its model, and the proof covers that only as far as the initial set, the reference set and the unsafe set leave room for it.

With the exact method, a ReLU network and a linear plant the stars at the samples are the reachable set itself, as long as `reach.exact` is true. The sets between the samples are always an over-approximation.

## In n2v

[`n2v.nncs.NNCS`](#n2v.nncs.NNCS) joins a plant and a controller. The guide [How to verify a closed loop](../how-to/control-systems/verify-a-closed-loop.md) shows its use. The method for the samples is that of NNV, described in [NNV: The Neural Network Verification Tool for Deep Neural Networks and Learning-Enabled Cyber-Physical Systems](https://doi.org/10.1007/978-3-030-53288-8_1) by Tran et al. (CAV 2020). NNV checks a linear plant at the ends of its substeps only.
