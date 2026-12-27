import pandas as pd
import pytest
import numpy as np
from scripts.aou import option_b_recovery as b
from codas.aou.cohort import _SPLIT_SQL, holdout_bucket
from codas.core.assay_alignment import align


def test_share():
    assert b.A == _SPLIT_SQL.replace("@split_salt", "0") + " >= 500"
    ids = np.arange(1, 10000)
    ok = np.array([holdout_bucket(int(x)) >= 500 for x in ids])
    b.verify(ids[ok])
    with pytest.raises(ValueError):
        b.verify(np.r_[ids[ok], ids[~ok][-1]])
    for k, (q, f) in b.sql("d").items():
        assert q.count("WHERE " + b.A) == q.count("FROM `") - (k == "dx")
        assert "person_id" in f


def test_cap():
    e = b.reserve({}, "minute", "abc", 5849100895640, 35)
    for k in ["minute", "new"]:
        with pytest.raises(PermissionError):
            b.reserve({"minute": e}, k, "abc", 5849100895640, 35)
    with pytest.raises(PermissionError):
        b.reserve({}, "minute", "abc", 10, 0)


def test_omics():
    x = pd.DataFrame({"participant_id": [1, 2]})
    y = pd.DataFrame(
        {
            "participant_id": [2, 1],
            "PROT_x": [12, 11],
            "blood_draw_lag_days": [0, 1],
            "has_wgs": [1, 0],
        }
    )
    r = dict(
        assays=["PROT_x"],
        time_source="assay_draw",
        max_abs_lag_days=2,
        same_release_linkage=True,
    )
    m, a = align(x, y, r)
    assert m.PROT_x.tolist() == [11, 12] and a == ["PROT_x"]
    for bad in [
        y.drop(columns="participant_id"),
        pd.concat([y, y]),
        y.assign(blood_draw_lag_days=4),
    ]:
        with pytest.raises(ValueError):
            align(x, bad, r)
    with pytest.raises(ValueError):
        align(x, y, dict(r, assays=["has_wgs"]))


def test_sleep_and_alignment():
    from scripts.aou.option_b_qc import sleep_valid

    cols = {i + "_" + j: [0] * 3 for i in b.STATES for j in b.STATES}
    s = pd.DataFrame(
        dict(**cols, bad=[0, 1, 0], n_epoch=600, asleep=590, awake=10, awakenings=1)
    )
    s.light_light = [589, 589, 588]
    s.wake_wake = 9
    s.light_wake = 1
    assert sleep_valid(s).tolist() == [True, False, False]


def test_packing_and_wear():
    from scripts.aou.option_b_tensor import unpack, qualification

    h = np.full((1, 112, 1440), 70, np.uint8)
    s = np.full_like(h, 1)
    s[:, 0] = 255
    s[:, 1] = 0
    s[:, 2, :360] = 255
    ok, vol, j = qualification(h, s)
    assert not ok[0, :3].any() and ok[0, 3:].all()
    for k, values in enumerate((h, s)):
        for a in values[0, :4]:
            np.testing.assert_array_equal(unpack(a.tobytes(), k), a)
    with pytest.raises(ValueError):
        unpack(bytes([0]) * 1440, 0)
    with pytest.raises(ValueError):
        unpack(bytes([45]) * 1439, 1)


def test_measurement_is_not_change():
    from scripts.aou.option_b_measure import EDGES, metrics, window

    rng = np.random.default_rng(36)
    days = np.tile(np.arange(112), 600)
    s = pd.DataFrame(dict(day=days, person_id=np.repeat(np.arange(600), 112)))
    for z in ["awake", "asleep", *b.STATES]:
        s[z] = rng.integers(80, 150, len(s))
    for i, j in EDGES:
        s[i + "_" + j] = rng.poisson(np.repeat(rng.uniform(1, 5, 600), 112))
    out = metrics(window(s))
    assert len(out["rates"]) == 12
    assert all(x["level"] > 0.8 and not x["measurement"] for x in out["rates"].values())


def test_gram_full_and_sparse():
    from scripts.aou.option_b_state import gram, gain, p, interior

    rng = np.random.default_rng(54)
    h = rng.integers(60, 120, (112, 1440), dtype="uint8")
    s = rng.integers(0, 100, h.shape, dtype="uint8")
    h[2:6, :] = 255
    s[:, 1000:1040] = 255
    u, _ = p.gap_safe_ewma(s, transform="log1p60", tau_min=1.5)
    for ok in [np.ones(112, bool), np.zeros(112, bool), np.arange(112) % 3 != 0]:
        fast = gram(h, u, ok)
        ref = p.evaluate_person_windows(h, s, ok, gain)
        for key in ref:
            np.testing.assert_allclose(fast[key], ref[key], atol=1e-8)
    sc = interior(h, s)
    assert (sc[:, 970:1070] == 255).all() and (sc[0, 800:950] < 255).all()


def test_signed_contrast_and_clock():
    from scripts.aou.option_b_probe import activity, diagnostic

    rng = np.random.default_rng(17)
    x = rng.integers(0, 8, 112)
    data = np.column_stack([np.arange(112), x, np.full(112, 60), np.full(112, 800)])
    y = rng.normal(0, 0.1, 112)
    y[1:] -= x[:-1]
    g = np.ones(112, bool)
    v, c = rng.normal(size=(2, 112))
    pos = diagnostic(data, g, y, v, c)
    neg = diagnostic(data, g, -y, v, c)
    assert pos[0, 0] > 0.3 and pos[0, 1] > 0.95
    np.testing.assert_allclose(neg, -pos)
    assert diagnostic(data, ~g, y, v, c) is None
    h = np.full((112, 1440), 70, np.uint8)
    s = np.full_like(h, 45)
    s[:, 1::2] = 255
    assert not activity(h, s)[0].any()


def test_resampling_uses_same_people_and_accounts_for_ties():
    from scripts.aou.option_b_precision import sb, joint_bound
    from scripts.aou.option_b_measure import split_stats

    rng = np.random.default_rng(4)
    a = rng.integers(0, 50, (660, 2, 2)).astype(float)
    a[:, :, 1] += a[:, :, 0]
    a[1:50, 0] = np.nan
    point, radius = joint_bound(a, 20)
    assert 0 < radius < 0.5
    for i in range(2):
        assert np.isclose(point[i], split_stats(*a[:, i].T))


def test_b1_receipts_are_bound_to_data_order_and_file(tmp_path, monkeypatch):
    from codas.agents import callbacks
    from codas.core.assay_alignment import check, ordered_hash, sha

    monkeypatch.setattr(callbacks, "ALLOWED_DATA_ROOTS", [tmp_path])
    f = tmp_path / "toy"
    f.write_text("toy")
    frame = pd.DataFrame(dict(participant_id=[1, 2, 3]))
    r = dict(ordered_keys=ordered_hash(frame), sha256=sha(f), share="A")
    check(frame, f, r)
    with pytest.raises(ValueError):
        check(frame.iloc[::-1], f, r)
    with pytest.raises(ValueError):
        check(frame, f, dict(r, share="B"))
    f.write_text("changed")
    with pytest.raises(ValueError):
        check(frame, f, r)


def test_retired_ingest_cannot_bill_or_read_manifest(tmp_path):
    from scripts.aou import option_b_share_a_multimodal_pipeline as old

    with pytest.raises(PermissionError):
        old._stream_bq_to_parquet(
            None, "", tmp_path, max_bytes_billed=1, stage_name="x"
        )
    with pytest.raises(PermissionError):
        old._extract_share_a_ids_from_tsv(tmp_path, ("person_id",))


def test_state_chunk_encoding(monkeypatch):
    from scripts.aou import option_b_state as t
    import json

    monkeypatch.setattr(t, "mask", np.ones((1, 112), bool), raising=False)
    monkeypatch.setattr(
        t,
        "arr",
        np.random.default_rng(5).integers(40, 80, (1, 2, 112, 1440), dtype="uint8"),
        raising=False,
    )
    assert json.loads(json.dumps(t.person(0)))[1][1] == 0


def test_both_directions_are_required_and_nothing_promotes():
    from scripts.aou.option_b_decision import decide

    r = {
        "rows": {
            k: dict(n=550, SB=0.56, gate=True, wear=0.0, median_abs=1.0)
            for k in ("gain", "spell", "minus15", "plus15", "interior")
        },
        "clinical": False,
    }
    for k in ["plus15", "minus15"]:
        r["rows"][k].update(SB=0.19, median_abs=0.49)
    assert decide(r)["temporal_specificity"] and not decide(r)["promotion"]
    r["rows"]["minus15"]["SB"] = 0.2
    assert not decide(r)["temporal_specificity"]
    r["rows"]["interior"]["n"] = 475
    assert not decide(r)["interior_continuity"]
    del r["rows"]["plus15"]
    with pytest.raises(ValueError):
        decide(r)
