"""Tests of the study on small simulated data: python -m pytest -q test_mi.py"""

import json
import os

import bn_statistics
import data
import models
import numpy as np
import pytest
import report
import study as planner
import torch
import train


ARMS = sorted({arm for arms in planner.STUDIES.values() for arm in arms} | {"SQRT-SKL>SQRT-SKL"})


@pytest.fixture(scope="module")
def dataset():
    """5 subjects, 6 channels, 2 classes, 2 sessions of 20 trials per subject, the classes in turn"""
    rng = np.random.RandomState(0)
    covs, labels = [], []
    for _ in range(5):
        A = np.eye(6) + 0.3 * rng.randn(6, 6)
        for k in range(40):
            Z = rng.randn(6, 30) * (1 + np.eye(6)[k % 2][:, None])
            covs.append(A @ Z @ Z.T @ A.T / 30)
            labels.append(k % 2)
    sessions = np.tile(np.repeat(["0", "1"], 20), 5)
    return np.array(covs), np.array(labels), np.repeat(np.arange(1, 6), 40), sessions


def test_split(dataset):
    """every subject is tested once, on the second half of its sessions"""
    _, labels, subjects, sessions = dataset
    tested = []
    for fold in range(5):
        parts = data.split(labels, subjects, sessions, 5, fold)
        assert {name: len(trials) for name, trials in parts.items()} == {
            "train": 120,
            **dict.fromkeys(("val", "test", "calib_val", "calib"), 20),
        }
        assert set(subjects[parts["calib"]]) == set(subjects[parts["test"]])
        assert (parts["calib"] % 20 < 10).all() and (parts["test"] % 20 >= 10).all()
        tested += parts["test"].tolist()
    assert len(set(tested)) == 100


@pytest.mark.parametrize("scope", train.SCOPES)
@pytest.mark.parametrize("arm", ARMS)
def test_train(dataset, scope, arm):
    if arm == "GBWBN":
        pytest.importorskip("yetanotherspdnet_main")
    hp = train.HP | {"sizes": [4, 3][-len(models.parse(arm)) :], "batch": 8, "epochs": 2, "beta_tensor": 0.02}
    out = train.train(dataset, scope, arm, 0, 1, hp, 5)
    assert np.isfinite(out["train_loss"]).all() and len(out["subjects"]["test"]) == 1
    assert ("source_batches" in out["test"]) == (scope == "pool")
    assert 0 <= out["test"]["adapted_all"][0] <= 1
    again = train.train(dataset, scope, arm, 0, 1, hp, 5)
    assert again["train_loss"] == out["train_loss"] and again["test"] == out["test"]
    json.dumps(out)


def test_seed_and_failure(dataset, tmp_path):
    hp = train.HP | {"sizes": [4], "batch": 8, "epochs": 1}
    losses = [train.train(dataset, "pool", "SQRT-AI", 0, seed, hp, 5)["train_loss"] for seed in (1, 2)]
    assert losses[0] != losses[1]
    job = {"scope": "pool", "arm": "MEAN-AI", "fold": 0, "seed": 1, "hp": hp | {"lr": 1e30}}
    train.run(dataset, job, str(tmp_path / "a" / "run.json"), 5)
    with open(tmp_path / "a" / "run.json") as f:
        assert "error" in json.load(f)


def test_non_finite_output_is_an_error():
    def model(*_):
        return torch.tensor([[1.0, 0.0], [float("nan"), 0.0], [0.0, 1.0]])

    assert train.is_correct(model, torch.zeros(3), torch.zeros(3), None).tolist() == [True, False, False]


@pytest.mark.parametrize("arm", ["MEAN-AI", "SCALF-SKL", "LW-AI", "ADA-AI", "SQRT-AI", "SQRT-SKL", "DIAG-SKL"])
def test_policies(dataset, arm):
    """ "batches" with one batch is "all", "tensor" keeps the mean, the options of the layer are restored"""
    X, domains = torch.from_numpy(dataset[0]), torch.zeros(200, dtype=int)
    net = models.Net(arm, 6, 2, train.HP | {"sizes": [4]})
    net(X[:16], domains[:16])
    layer, state = net.batchnorms[0], {k: v.clone() for k, v in net.state_dict().items()}
    result = {}
    for policy, batches in (
        ("all", [range(0, 80), range(80, 160)]),
        ("batches", [range(160)]),
        ("tensor", [range(160)]),
    ):
        net.load_state_dict(state)
        bn_statistics.reestimate(net, X, domains, [np.array(b) for b in batches], policy)
        result[policy] = {k: v.clone() for k, v in net.state_dict().items() if "running" in k}
    assert layer.momentum == 0.1 and getattr(layer, "tensor_momentum", 0.1) == 0.1
    for key, value in result["all"].items():
        torch.testing.assert_close(value, result["batches"][key])
    key = "batchnorms.0.running_mean"
    torch.testing.assert_close(result["tensor"][key], state[key])
    assert not torch.allclose(result["all"][key], state[key], rtol=1e-3)


@pytest.mark.parametrize("geometry", ["AI", "SKL"])
def test_new_subject(dataset, geometry):
    """
    Adaptation to a subject absent from training: only its statistics change, the biases are shared, and the
    outputs of SQRT are the ones of ADA, since Q = I for a new subject
    """
    X, domains = torch.from_numpy(dataset[0]), torch.arange(200) // 40
    outputs = []
    for kind in ("ADA", "SQRT"):
        torch.manual_seed(0)
        net = models.Net(f"{kind}-{geometry}", 6, 2, train.HP | {"sizes": [4]}, n_domains=5)
        net(X[:16], domains[:16])
        before = {k: v.clone() for k, v in net.state_dict().items()}
        bn_statistics.reestimate(net, X, domains, [np.arange(160, 180)], "all")
        changed = {k for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
        assert changed and all(k.startswith("batchnorms.0.batchnorms.4.") or k.endswith("seen") for k in changed)
        net.eval()
        outputs.append(net(X[180:], domains[180:]))
    torch.testing.assert_close(*outputs)


def test_placement(dataset):
    """BiMap -> BN -> ReEig, or with the option after BiMap -> ReEig -> BN"""
    X = torch.from_numpy(dataset[0])
    for arm in ("MEAN-AI", "MEAN-AI-after"):
        net = models.Net(arm, 6, 2, train.HP | {"sizes": [4], "eps": 0.5})
        Z = net.bimaps[0](X)
        if arm == "MEAN-AI":
            Z = net.reeigs[0](net.batchnorms[0](Z))
        else:
            Z = net.batchnorms[0](net.reeigs[0](Z))
        torch.testing.assert_close(net.batchnorm_output(net.batchnorm_input(X, None, 0), None, 0), Z)


def test_realign(dataset):
    """SQRTR: symmetric whitening matrix, same covariance"""
    X = torch.from_numpy(dataset[0])
    net = models.Net("SQRTR-AI", 6, 2, train.HP | {"sizes": [4]})
    for k in range(5):
        net(X[40 * k : 40 * (k + 1)], None)
    layer = net.batchnorms[0]
    M = layer.running_whiteTensor.clone()
    models.realign(layer)
    S = layer.running_whiteTensor
    assert not torch.allclose(M, M.T)
    torch.testing.assert_close(S, S.T)
    torch.testing.assert_close(S @ S, M.T @ M)


def test_common_rotation(dataset):
    """
    Q of SQRT: the mean of the subjects for a new one. With equal rotations for all the subjects, the new subject gets
    this rotation, and its trials are whitened as with Q = I up to this rotation
    """
    X, domains = torch.from_numpy(dataset[0]), torch.arange(200) // 40
    net = models.Net("SQRT-AI", 6, 2, train.HP | {"sizes": [4], "beta": 0.5}, n_domains=5)
    for k in range(5):
        net(X[8 * k : 8 * (k + 1)], domains[8 * k : 8 * (k + 1)])
    old, new = net.batchnorms[0].batchnorms[0], net.batchnorms[0].batchnorms[4]
    Q, alignment = bn_statistics.common_rotation([old, old])
    torch.testing.assert_close(Q @ Q.T, torch.eye(10, dtype=torch.float64))
    assert torch.trace(Q).item() / 10 == pytest.approx(alignment) and alignment < 0.999
    S = []
    for start in (False, True):
        if start:
            bn_statistics.start_from(new, Q)
        bn_statistics.reestimate(net, X, domains, [np.arange(160, 180)], "all")
        vectors = new.fisher_vec_fun(net.bimaps[0](X[180:]), new.running_mean)
        white = new._tensor_norm_white(vectors, (new.running_rotation, new.running_whiteTensor))
        S.append(new.coordinates_transport_fun(white, new.running_mean, new.Covbias))
    torch.testing.assert_close(S[1], S[0] @ Q.T)


def test_warm_up(dataset):
    """step 1 / b at batch b until beta, for all the formats"""
    X = torch.from_numpy(dataset[0])
    for arm in ("MEAN-AI", "SCAL-AI", "DIAG-AI", "LW-AI"):
        layer = models.make_batchnorm(*models.parse(arm)[0], 6, train.HP)
        means = []
        for k in range(2):
            models.warm_up(layer, train.HP)
            means.append(layer.mean_fun(X[40 * k : 40 * (k + 1)]))
            layer(X[40 * k : 40 * (k + 1)])
        torch.testing.assert_close(layer.running_mean, layer.geodesic_fun(*means, 0.5), rtol=1e-6, atol=1e-8)


def test_vectorization_gradient():
    """the vectorization of Net is isometric, with an exact gradient on symmetric matrices"""
    A, D = torch.randn(2, 5, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    A, D = (A + A.T).requires_grad_(), D + D.T
    c = torch.arange(15.0, dtype=torch.float64)
    v = models.SymMatrixToCoordinates.apply(A)
    torch.testing.assert_close(v.norm(), A.norm())
    (v @ c).backward()
    torch.testing.assert_close((A.grad * D).sum(), models.SymMatrixToCoordinates.apply(D) @ c)


def test_draws():
    for dataset, n_blocks in planner.SIZES:
        settings = planner.draws(dataset, n_blocks)
        assert settings == planner.draws(dataset, n_blocks) and len(settings) == 48
        sizes = [tuple(hp["sizes"]) for hp, _, _ in settings]
        assert all(sizes.count(size) == 12 for size in set(sizes))
        assert {fold for _, fold, _ in settings} == set(range(data.DATASETS[dataset]["n_folds"]))


def simulate(study):
    """simulated runs until the end of the study; number of runs"""
    n = 0
    for _ in range(5):
        todo = study.needed()[1]
        if not todo:
            return n
        for path, job in todo.items():
            rng = np.random.RandomState(abs(hash(path)) % 2**32)
            # easy and hard folds, best setting: draw 7; the arms differ by 1 point
            value = 0.4 + 0.05 * job["fold"] - 0.001 * abs(job["draw"] - 7) + 0.01 * job["arm"].startswith("SQRT")
            scores = {f"{a}_{p}": [value + 0.001 * rng.rand()] for a, p in [("adapted", "all"), ("adapted", "batches")]}
            result = {"val": scores, "test": scores, "seconds_per_step": 0.01}
            if job["draw"] == 8:
                result = {"error": "FloatingPointError"}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(job | result, f)
            n += 1
    raise AssertionError("the study does not end")


def test_planner(tmp_path, monkeypatch):
    """number of runs, selection in spite of the folds and of the failures, report"""
    monkeypatch.setattr(planner, "RESULTS", str(tmp_path))
    arms = ["MEAN-AI", "LW-AI", "ADA-AI", "SQRT-AI"]
    study = planner.Study("main", "BNCI2014_001", ["pool"], arms)
    n = simulate(study)
    # the confirmation runs of the selected setting are final runs
    assert n == len(arms) * (48 + 3 * 3 + 9 * 3 - 3)
    again = planner.Study("main", "BNCI2014_001", ["pool"], arms)
    assert not again.needed()[1]
    assert all(row["draw"] == 7 and 8 not in row["top"] for row in again.selected.values())
    results = report.finished(again)
    rows = list(report.rows_of(results, "MEAN-AI"))
    assert [row["arm"] for row in rows] == arms and rows[3]["better"] == "9/9" and rows[3]["vs MEAN-AI"] == "+1.0"
    assert len(list(report.planned(results))) == 3
    momentum = planner.Study("momentum", "BNCI2014_001", arms=["MEAN-AI", "SQRT-AI"])
    assert simulate(momentum) == (4 + 5) * 27
    assert len(report.finished(momentum)) == 9


def test_holm():
    np.testing.assert_allclose(report.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
