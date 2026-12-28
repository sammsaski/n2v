"""The perturbations of an image: what they compute, that their sets hold every perturbed image, and `verify`."""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v import perturbations as P


def picture(seed=0, shape=(2, 7, 9)):
    """Noise, the hardest image: every pixel differs from its neighbours. Some pixels are at the ends 0 and 1."""
    return np.clip(np.random.default_rng(seed).uniform(-0.1, 1.1, size=shape), 0.0, 1.0)


IMAGE = picture() / 2

FAMILIES = {
    "rotation": lambda x, **o: P.Rotation(x, (-20, 35), **o),
    "vertical translation": lambda x, **o: P.Translation(x, (-1.5, 2.2), direction=(1, 0), **o),
    "diagonal translation": lambda x, **o: P.Translation(x, (0, 2), direction=(1, -1), **o),
    "scaling": lambda x, **o: P.Scaling(x, (0.7, 1.4), **o),
    "blur": lambda x, **o: P.GaussianBlur(x, (0.4, 1.5), **o),
    "blur from none": lambda x, **o: P.GaussianBlur(x, (0, 1.0), **o),
    "brightness": lambda x, **o: P.Brightness(x, (-0.3, 0.4), **o),
    "contrast": lambda x, **o: P.Contrast(x, (0.5, 1.7), **o),
    "gamma": lambda x, **o: P.Gamma(x, (0.4, 2.5), **o),
    "haze": lambda x, **o: P.Haze(x, (0, 0.6), **o),
    "motion blur": lambda x, **o: P.MotionBlur(x, 5, angle=30, strength=(0, 1), **o),
    "blend": lambda x, **o: P.Blend(x, picture(9), (0, 1), **o),
}


def network(shape=(2, 7, 9), classes=3, seed=0):
    torch.manual_seed(seed)
    c, h, w = shape
    return nn.Sequential(nn.Conv2d(c, 4, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * h * w, classes)).double().eval()


# ---- what the perturbations compute -------------------------------------------------------------------------------

def grid_sampled(x, matrix):
    """The transform by torch: `matrix` maps output to input coordinates (x, y) in pixels from the center."""
    c, h, w = x.shape
    size = np.diag([w / 2, h / 2])
    theta = np.linalg.inv(size) @ matrix @ np.block([[size, np.zeros((2, 1))], [np.zeros((1, 2)), np.ones((1, 1))]])
    grid = F.affine_grid(torch.tensor(theta)[None], (1, c, h, w), align_corners=False)
    return F.grid_sample(torch.tensor(x)[None], grid, align_corners=False, padding_mode="zeros")[0].numpy()


@pytest.mark.parametrize("degrees", [-20, 0, 13.7, 90, 180])
def test_a_rotation_is_that_of_torch(degrees):
    """Counterclockwise, about the center, bilinear, with black outside: as torchvision's rotate."""
    x, a = picture(shape=(2, 8, 9)), np.deg2rad(degrees)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0]])
    np.testing.assert_allclose(P.Rotation(x, (-180, 180)).apply(degrees), grid_sampled(x, turn), atol=1e-9)


def test_a_rotation_by_a_quarter_turn_is_counterclockwise():
    x = picture(shape=(1, 6, 6))
    np.testing.assert_allclose(P.Rotation(x, (0, 90)).apply(90)[0], np.rot90(x[0]), atol=1e-12)


@pytest.mark.parametrize("factor", [0.6, 1.0, 1.8])
def test_a_scaling_is_that_of_torch(factor):
    x = picture()
    shrink = np.array([[1 / factor, 0, 0], [0, 1 / factor, 0]])
    np.testing.assert_allclose(P.Scaling(x, (0.5, 2)).apply(factor), grid_sampled(x, shrink), atol=1e-9)


def test_a_translation_by_whole_pixels_moves_the_image_down_and_right():
    x = picture()
    moved = P.Translation(x, (0, 2), direction=(1, 1)).apply(2)
    np.testing.assert_allclose(moved[:, 2:, 2:], x[:, :-2, :-2], atol=1e-12)
    assert np.all(moved[:, :2] == 0) and np.all(moved[:, :, :2] == 0)


def test_the_blur_is_that_of_scipy():
    from scipy.ndimage import gaussian_filter
    x = picture()
    blur = P.GaussianBlur(x, (0, 1.2), radius=4)
    expected = np.stack([gaussian_filter(channel, 1.2, radius=4, mode="mirror") for channel in x])
    np.testing.assert_allclose(blur.apply(1.2), expected, atol=1e-12)
    np.testing.assert_array_equal(blur.apply(0), x)


def test_the_simple_perturbations_follow_their_formulas():
    x = picture()
    np.testing.assert_allclose(P.Brightness(x, (0, 1)).apply(0.2), np.minimum(x + 0.2, 1))
    np.testing.assert_allclose(P.Contrast(x, (0, 2)).apply(1.5), np.clip(x.mean() + 1.5 * (x - x.mean()), 0, 1))
    np.testing.assert_allclose(P.Gamma(x, (0.5, 2)).apply(2), x ** 2)
    np.testing.assert_allclose(P.Haze(x, (0, 1), color=0.8).apply(0.25), 0.75 * x + 0.25 * 0.8)
    line = P.MotionBlur(np.eye(5)[None], 3, angle=0).apply(1)[0]        # each row is averaged over 3 pixels
    np.testing.assert_allclose(line[2], [0, 1 / 3, 1 / 3, 1 / 3, 0], atol=1e-12)


# ---- the sets ------------------------------------------------------------------------------------------------------

def assert_covered(perturbation, sets, values, tol=0.0):
    """Each perturbed image lies in one of the sets, judged by the best multiple of the first variable."""
    bounds = perturbation.cuts(len(sets))
    for value in values:
        image = perturbation.apply(value).transpose(1, 2, 0)
        for star, low, high in zip(sets, bounds, bounds[1:]):
            if low <= value <= high:
                t = 2 * (value - low) / (high - low) - 1
                line = star.V[..., 0] + star.V[..., 1] * t
                room = np.sum(np.abs(star.V[..., 2:]), axis=-1) + star.rounding_radius
                assert np.all(np.abs(image - line) <= room + tol), (value, np.max(np.abs(image - line) - room))


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("pieces", [1, 7])
def test_the_sets_hold_every_perturbed_image(name, pieces):
    for seed in range(3):
        perturbation = FAMILIES[name](picture(seed))
        low, high = perturbation.range
        values = np.concatenate([np.linspace(low, high, 101), np.random.default_rng(seed).uniform(low, high, 200)])
        assert_covered(perturbation, perturbation.sets(pieces), values)


@pytest.mark.parametrize("name", FAMILIES)
def test_the_error_beside_the_line_shrinks_with_the_pieces(name):
    """Catches a bound that is right but useless: 16 times as many pieces leave a fraction of the error."""
    perturbation = FAMILIES[name](picture())
    def error(pieces):
        return max(np.abs(star.V[..., 2:]).sum() for star in perturbation.sets(pieces))
    assert error(32) <= 0.3 * error(2) + 1e-9


def test_the_error_is_close_to_what_samples_show():
    """The rotation of noise by one degree: the error of the set is at most twice the true distance to a line."""
    perturbation = P.Rotation(picture(), (10, 11))
    star, = perturbation.sets(1)
    images = np.stack([perturbation.apply(v) for v in np.linspace(10, 11, 401)]).transpose(0, 2, 3, 1)
    t = np.linspace(-1, 1, 401)[:, None, None, None]
    seen = np.abs(images - star.V[..., 0] - star.V[..., 1] * t).max(axis=0)
    room = np.abs(star.V[..., 2:]).sum(axis=-1)
    assert room.sum() < 2 * seen.sum() + 1e-6


@pytest.mark.parametrize("name", ["brightness", "contrast", "haze", "motion blur", "blend"])
def test_a_line_of_images_without_clipping_is_exact(name):
    """One variable and no error, so the exact method decides the property."""
    star, = FAMILIES[name](picture(), clip=None).sets(1)
    assert star.num_generators == 1 and np.max(star.rounding_radius) < 1e-9


def test_a_pixel_at_the_limit_needs_no_error():
    """Black pixels of a darker or brighter image move on a line from the start, up to rounding."""
    x = np.array([[[0.0, 0.3, 1.0]]])
    for name, low, high in (("darker", -0.2, 0.0), ("brighter", 0.0, 0.2)):
        star, = P.Brightness(x, (low, high)).sets(1)
        assert star.num_generators == 1, name
        assert_covered(P.Brightness(x, (low, high)), [star], np.linspace(low, high, 30))


def test_the_derivatives_of_a_blur_and_a_gamma_are_bounded():
    """Against finite differences, for intervals wide enough that each term of the bound counts."""
    for perturbation, spans in ((P.GaussianBlur(picture(), (0, 1.5), radius=3), [(0.45, 0.35), (0.9, 0.5)]),
                                (P.Gamma(picture(), (0.2, 3)), [(0.6, 0.4), (2.0, 0.9)])):
        for middle, half in spans:
            least, most = perturbation._slopes(np.array([middle]), half)
            t = np.linspace(middle - half, middle + half, 2001)
            slopes = np.diff(perturbation._images(t), axis=0) / np.diff(t)[:, None, None, None]
            assert np.all(slopes >= least - 1e-6) and np.all(slopes <= most + 1e-6)


def test_the_ranges_of_the_kernel_hold_each_weight():
    """Also where the derivative of exp(-k^2 / (2 s^2)) has its peak inside the interval, at s = k / sqrt(3)."""
    perturbation = P.GaussianBlur(np.zeros((1, 9, 9)), (0, 2.5), radius=4)
    for middle, half in ((0.6, 0.05), (0.6, 0.3), (1.15, 0.1), (1.0, 0.9), (0.02, 0.02)):
        w, dw, most, far_w, far_dw = (a[0] for a in perturbation._weight_ranges(np.array([middle]), half))
        t = np.linspace(max(middle - half, 1e-3), middle + half, 2001)[:, None]
        g = np.exp(-np.arange(-4, 5) ** 2 / (2 * t ** 2))
        weights = g / g.sum(axis=1, keepdims=True)
        slopes = weights * (np.arange(-4, 5) ** 2 - np.sum(weights * np.arange(-4, 5) ** 2, axis=1, keepdims=True)) / t ** 3
        assert np.all(np.abs(weights - w) <= far_w + 1e-12) and np.all(weights <= most + 1e-12)
        assert np.all(np.abs(slopes - dw) <= far_dw + 1e-9)


def test_the_blur_of_one_bright_pixel_needs_every_term_of_its_bound():
    """At a bright pixel all terms have one sign, so a missing one shows."""
    impulse = np.zeros((1, 9, 9))
    impulse[0, 4, 4] = 1.0
    perturbation = P.GaussianBlur(impulse, (0, 2), radius=4)
    perturbation._padded, perturbation._level = perturbation._padded + perturbation._level, 0.0
    least, most = perturbation._slopes(np.array([0.7]), 0.01)
    t = np.linspace(0.69, 0.71, 201)
    slopes = np.diff(perturbation._images(t), axis=0)[:, 0, 4, 4] / np.diff(t)
    assert least[0, 0, 4, 4] <= slopes.min() and slopes.max() <= most[0, 0, 4, 4]
    assert most[0, 0, 4, 4] - least[0, 0, 4, 4] < 2 * (slopes.max() - slopes.min())


def test_a_normalization_is_applied_after_the_perturbation():
    x, mean, std = picture(), (0.4, 0.5), (0.2, 0.3)
    plain, scaled = P.Rotation(x, (0, 3)), P.Rotation(x, (0, 3), normalize=(mean, std))
    np.testing.assert_allclose(scaled.apply(2), (plain.apply(2) - np.reshape(mean, (2, 1, 1))) / np.reshape(std, (2, 1, 1)))
    assert_covered(scaled, scaled.sets(2), np.linspace(0, 3, 50))


def test_an_occlusion_covers_every_position_and_color():
    x = picture()
    patch = P.Occlusion(x, (3, 2))
    sets = patch.sets()
    assert len(sets) == patch.num_positions == 5 * 8
    lb, ub = sets[patch.positions.index((4, 6))].estimate_bounds()
    lb, ub = (v.reshape(7, 9, 2).transpose(2, 0, 1) for v in (lb, ub))
    inside = np.zeros((7, 9), dtype=bool)
    inside[4:7, 6:8] = True
    assert np.all(lb[:, inside] <= 0) and np.all(ub[:, inside] >= 1)
    np.testing.assert_allclose(lb[:, ~inside], x[:, ~inside], atol=1e-12)
    np.testing.assert_allclose(ub[:, ~inside], x[:, ~inside], atol=1e-12)
    black = P.Occlusion(x, (3, 2), values=0.0, positions=[(0, 0), (1, 1)])
    assert [s.num_generators for s in black.sets()] == [0, 0]
    assert np.all(black.apply((1, 1), 0.0)[:, 1:4, 1:3] == 0)
    assert P.Occlusion(x, (3, 2), stride=3).positions == [(r, c) for r in (0, 3, 4) for c in (0, 3, 6, 7)]


# ---- verify --------------------------------------------------------------------------------------------------------

def margin_network(threshold):
    """Two scores whose difference is the mean pixel minus `threshold`."""
    net = nn.Sequential(nn.Flatten(), nn.Linear(4, 2)).double().eval()
    with torch.no_grad():
        net[1].weight.copy_(torch.tensor([[0.25] * 4, [0.0] * 4]))
        net[1].bias.copy_(torch.tensor([0.0, threshold]))
    return net


def test_verify_finds_the_limit_of_a_brightness():
    """All pixels are 0.5, so class 0 holds while the added brightness is above -0.2."""
    x, net = np.full((1, 2, 2), 0.5), margin_network(0.3)
    proof = P.Brightness(x, (-0.19, 0.4)).verify(net, label=0)
    assert proof.verdict == "UNSAT" and proof.open == ()
    broken = P.Brightness(x, (-0.25, 0.4)).verify(net, label=0)
    assert broken.verdict == "SAT" and broken.parameter <= -0.2
    y = net(torch.tensor(broken.image)[None])[0]
    assert y[1] >= y[0]
    np.testing.assert_allclose(broken.image, P.Brightness(x, (-0.25, 0.4)).apply(broken.parameter))


def test_verify_names_the_part_that_it_could_not_prove():
    """Without samples nothing refutes the property, and the open part closes in on the values that break it."""
    x, net = np.full((1, 2, 2), 0.5), margin_network(0.3)
    answer = P.Brightness(x, (-0.4, 0.4)).verify(net, label=0, samples=0, max_pieces=200)
    assert answer.verdict == "UNKNOWN"
    assert min(a for a, _ in answer.open) == -0.4
    assert -0.2 <= max(b for _, b in answer.open) < -0.19
    assert "-0.4" in str(answer)


@pytest.mark.parametrize("name", FAMILIES)
def test_verify_agrees_with_a_fine_grid(name):
    verdicts = set()
    for seed in range(4):
        net, x = network(seed=seed), picture(seed)
        perturbation = FAMILIES[name](x)
        grid = np.stack([perturbation.apply(v) for v in np.linspace(*perturbation.range, 300)])
        scores = net(torch.tensor(grid)).detach().numpy()
        label = int(net(torch.tensor(x)[None]).argmax())
        others = np.delete(scores, label, axis=1).max(axis=1)
        answer = perturbation.verify(net, label=label, max_pieces=40)
        verdicts.add(answer.verdict)
        assert not (answer.verdict == "UNSAT" and np.any(others >= scores[:, label]))
        if answer.verdict == "SAT":
            y = net(torch.tensor(answer.image)[None])[0].detach().numpy()
            assert np.delete(y, label).max() >= y[label]
    assert "UNSAT" in verdicts or "SAT" in verdicts


def test_verify_takes_an_unsafe_set_and_float32_networks():
    x, net = np.full((1, 2, 2), 0.5), margin_network(0.3).float()
    unsafe = n2v.HalfSpace([[1.0, 0.0]], [0.2])         # score 0 below 0.2
    assert P.Brightness(x, (-0.1, 0.1)).verify(net, unsafe=unsafe).verdict == "UNSAT"
    assert P.Brightness(x, (-0.4, 0.1)).verify(net, unsafe=unsafe).verdict == "SAT"


def test_verify_an_occlusion():
    x, net = np.full((1, 2, 2), 0.5), margin_network(0.3)
    assert P.Occlusion(x, (1, 1), values=(0.0, 1.0)).verify(net, label=0).verdict == "UNSAT"    # at worst 0.375
    broken = P.Occlusion(x, (2, 1), values=(0.0, 1.0)).verify(net, label=0)                     # at worst 0.25
    assert broken.verdict == "SAT" and broken.parameter in [(0, 0), (0, 1)]


class BatchDependent(nn.Module):
    """Adds `error` to the first output of every image, but only when several images run together."""

    def __init__(self, error):
        super().__init__()
        self.error = error

    def forward(self, x):
        y = x.flatten(1).clone()
        if len(x) > 1:
            y[:, 0] += self.error
        return y


SEARCHES = {
    "path": lambda x: P.Brightness(x, (0.0, 0.25)),
    "occlusion": lambda x: P.Occlusion(x, (1, 1), values=(0.5, 1.0)),
}


@pytest.mark.parametrize("search", SEARCHES)
def test_an_output_on_the_border_of_a_strict_row_is_not_unsafe(search):
    """No pixel falls below 0.5, and the unsafe set is open there (review of sammsaski/n2v#107)."""
    x, net = np.full((1, 1, 2), 0.5), nn.Sequential(nn.Identity()).eval()
    perturbation = SEARCHES[search](x)
    assert perturbation.verify(net, unsafe=n2v.HalfSpace([[1.0, 0.0]], [0.5], strict=[True])).verdict != "SAT"
    assert perturbation.verify(net, unsafe=n2v.HalfSpace([[1.0, 0.0]], [0.5])).verdict == "SAT"


@pytest.mark.parametrize("search", SEARCHES)
def test_a_counterexample_is_confirmed_on_its_image_alone(search, monkeypatch):
    """Outputs that are unsafe only within a batch are no counterexample, and the search goes on after them."""
    x, net = np.full((1, 1, 2), 0.5), BatchDependent(-1e-3).eval()
    # The sets are not the point here, and they cannot be computed for a network that looks at its batch.
    monkeypatch.setattr("n2v.perturbations._common.Question.proves", lambda *_, **__: False)
    perturbation = SEARCHES[search](x)
    assert perturbation.verify(net, unsafe=n2v.HalfSpace([[1.0, 0.0]], [0.4995])).verdict == "UNKNOWN"
    later = perturbation.verify(net, unsafe=[{"Hg": n2v.HalfSpace([[1.0, 0.0]], [2.0])},
                                             {"Hg": n2v.HalfSpace([[-1.0, 0.0]], [-0.7])}])
    assert later.verdict == "SAT" and later.image[0, 0, 0] >= 0.7


def test_verify_names_the_positions_of_a_patch_that_it_could_not_prove():
    x, net = np.full((1, 2, 2), 0.5), margin_network(0.3)
    answer = P.Occlusion(x, (2, 1), values=(0.0, 1.0)).verify(net, label=0, samples=0)
    assert answer.verdict == "UNKNOWN" and answer.open == ((0, 0), (0, 1))


def test_the_image_may_be_a_tensor_with_a_batch_axis_or_a_gray_matrix():
    x = picture(shape=(1, 7, 9))
    for form in (torch.tensor(x), torch.tensor(x)[None], x[0], x.astype(np.float32)):
        np.testing.assert_allclose(P.Brightness(form, (0, 1)).apply(0), x, atol=1e-7)


@pytest.mark.parametrize("make, message", [
    (lambda: P.Rotation(np.zeros((7, 9, 3)), (0, 1)), "channels first"),
    (lambda: P.Rotation(np.zeros((2, 2, 7, 9)), (0, 1)), "one image"),
    (lambda: P.Rotation(np.full((1, 2, 2), 200.0), (0, 1)), "clip"),
    (lambda: P.Rotation(np.full((1, 2, 2), np.nan), (0, 1)), "finite"),
    (lambda: P.Rotation(np.zeros((1, 2, 2)), (3, 1)), "range"),
    (lambda: P.Scaling(np.zeros((1, 2, 2)), (0, 1)), "positive"),
    (lambda: P.GaussianBlur(np.zeros((1, 2, 2)), (-1, 1)), "negative"),
    (lambda: P.GaussianBlur(np.zeros((1, 4, 4)), (0, 2)), "radius"),
    (lambda: P.Occlusion(np.zeros((1, 4, 4)), (5, 1)), "patch"),
    (lambda: P.Occlusion(np.zeros((1, 4, 4)), (1, 1), positions=[(4, 0)]), "position"),
    (lambda: P.Blend(np.zeros((1, 4, 4)), np.zeros((1, 4, 5)), (0, 1)), "shape"),
    (lambda: P.Brightness(np.zeros((1, 2, 2)), (0, 1)).verify(margin_network(0.3)), "label"),
    (lambda: P.Brightness(np.zeros((1, 2, 2)), (0, 1)).verify(margin_network(0.3), label=2), "label"),
])
def test_a_wrong_argument_is_named(make, message):
    with pytest.raises((ValueError, TypeError), match=message):
        make()


@pytest.mark.parametrize("make, message", [
    (lambda: P.Brightness(IMAGE, (0.5, np.nextafter(0.5, 1))), r"0\.5.*narrower than"),
    (lambda: P.Contrast(IMAGE, (1, 1 + 1e-12)), "narrower than"),
    (lambda: P.Rotation(IMAGE, (-1e-10, 1e-10)), "narrower than"),
    (lambda: P.Scaling(IMAGE, (1e-320, 2e-320)), "narrower than"),
    (lambda: P.Scaling(IMAGE, (1e-5, 1)), "at least 0.01"),
    (lambda: P.Rotation(IMAGE, (1e300, 1.1e300)), r"1\.1e\+300.*beyond"),
    (lambda: P.Translation(IMAGE, (0, 1e9)), "beyond"),
    (lambda: P.Rotation(IMAGE, (0, 2e-9)).sets(10 ** 6), "too many"),
    (lambda: P.Occlusion(IMAGE, (1, 1), values=(0, 2)), "clip"),
    (lambda: P.Occlusion(IMAGE, (1, 1), values=-0.1), "clip"),
    (lambda: P.Occlusion(IMAGE, (1, 1), values=(0, 1), clip=(0, 0.5)), "clip"),
])
def test_a_range_that_cannot_be_computed_is_named(make, message):
    with pytest.raises(ValueError, match=message):
        make()


@pytest.mark.parametrize("family, values", [
    (P.Brightness, (0.1, 0.1 + 2e-9)), (P.Contrast, (1, 1 + 2e-9)), (P.Rotation, (0, 2e-9)), (P.Scaling, (1, 1 + 2e-9)),
    (P.Scaling, (0.01, 0.011)), (P.Gamma, (1, 1 + 2e-9)), (P.Translation, (-2e-9, 0)), (P.GaussianBlur, (1, 1 + 2e-9)),
])
def test_the_narrowest_ranges_still_give_sets_that_hold_the_images(family, values):
    options = {"radius": 1} if family is P.GaussianBlur else {}
    perturbation = family(IMAGE, values, **options)
    lower, upper = perturbation.sets()[0].bounds()
    for t in np.linspace(*values, 7):
        image = perturbation.apply(t).transpose(1, 2, 0).reshape(-1)
        assert np.all(image >= lower.reshape(-1)) and np.all(image <= upper.reshape(-1))


def test_a_colour_outside_the_clip_is_taken_without_a_clip():
    assert P.Occlusion(IMAGE, (1, 1), values=(0, 2), clip=None).values == (0.0, 2.0)


def test_a_piece_is_not_halved_without_end(monkeypatch):
    """One value that no set proves used to be halved until its piece was empty."""
    from n2v.perturbations import _common, path
    monkeypatch.setattr(path.PathPerturbation, "_star", lambda self, low, high: (low, high))
    monkeypatch.setattr(_common.Question, "proves", lambda self, piece, programs=True: not piece[0] <= 0.3 <= piece[1])
    result = P.Brightness(np.zeros((1, 2, 2)), (0, 1)).verify(margin_network(5.0), label=1, max_pieces=10_000, samples=0)
    assert result.verdict == "UNKNOWN" and result.num_sets < 200
    (low, high), = result.open
    assert low <= 0.3 <= high and 0 < high - low < 1e-8


@pytest.mark.parametrize("label", [False, True])
def test_boolean_label_matches_integer(label):
    scores = [-2., -1.] if not label else [-1., -2.]
    path = P.Brightness([scores], (0., .1), clip=None)
    result = path.verify(nn.Sequential(nn.Flatten()), label=label)
    assert result.verdict == "SAT"


def test_spatial_output_uses_channel_first_order():
    path = P.Brightness([[[0., 0.]], [[.75, 0.]]], (0., .25))
    # Entry 1 ranges from 0 to .25 in CHW order, but starts at .75 in HWC.
    unsafe = n2v.HalfSpace([[0, 1, 0, 0]], [.125])
    result = path.verify(nn.Sequential(nn.Identity()), unsafe=unsafe, samples=0, pieces=1, max_pieces=1)
    assert result.verdict == "UNKNOWN"


def test_fill_does_not_erase_interior_values_or_slopes():
    path = P.Translation([[0., 1., 2.]], (0, .5), fill=2.**60, clip=None)
    assert path.apply(.25)[0, 0, 1] == .75
    least, most = path._slopes(np.array([.25]), .1)
    assert least[0, 0, 0, 1] <= -1 <= most[0, 0, 0, 1]
    lo, hi = path.sets()[0].estimate_bounds()
    assert lo[0, 1, 0] <= .5 <= 1 <= hi[0, 1, 0]


@pytest.mark.parametrize("angle", [360 * 2**52, -360. * 2**52])
def test_whole_turns_are_horizontal(angle):
    path = P.MotionBlur([[0., 1., 0.]], 3, angle=angle)
    assert path.apply(1)[0, 0, 1] == 1/3
    assert path.sets()[0].estimate_bounds()[0][0, 1, 0] <= 1/3


def test_large_integer_quarter_turn_is_vertical():
    path = P.MotionBlur([[0., 1., 0.]], 3, angle=360 * 2**52 + 90)
    np.testing.assert_array_equal(path.apply(1), path.image)


@pytest.mark.parametrize("kind", ["patch", "blend", "tiny"])
def test_normalized_pixel_is_enclosed(kind):
    from fractions import Fraction
    if kind == "patch":
        path = P.Occlusion([[1]], (1, 1), values=1, normalize=(0, 3))
        exact = Fraction(1, 3)
    elif kind == "blend":
        path = P.Blend([[1]], [[1]], normalize=(-2.**60, 1))
        exact = 2**60 + 1
    else:
        path = P.Occlusion([[0]], (1, 1), values=2.**-100, normalize=(0, 2.**1000))
        exact = Fraction(1, 2**1100)
    star, = path.sets()
    gap = abs(exact - Fraction(star.center.item()))
    radius = sum(abs(Fraction(v)) for v in star.generators.ravel())
    assert gap <= radius + Fraction(star.rounding_radius.item())
