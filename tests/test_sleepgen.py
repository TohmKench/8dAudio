import json
import os
import subprocess

import numpy as np
import pytest

from sleepgen import engine, layers
from sleepgen.dsp import SR, loudness_lufs
from sleepgen.recipes import BASES, available_bases, random_recipe


def _render_raw(recipe, seconds, chunk_s):
    mix = engine.Mix(recipe)
    n, chunk = int(seconds * SR), int(chunk_s * SR)
    out = []
    while n > 0:
        k = min(chunk, n)
        out.append(mix.raw(k))
        n -= k
    return np.concatenate(out)


@pytest.mark.parametrize("spec", [
    {"type": "noise", "params": {"color": "brown", "lowpass_hz": 500}, "pan": {"mode": "circle"}},
    {"type": "noise", "params": {"color": "pink"}, "drift": {"depth_db": 2}},
    {"type": "fan", "params": {}},
    {"type": "binaural", "params": {"carrier_hz": 150, "beat_hz": 2}},
    {"type": "drone", "params": {"freq_hz": 528}, "pan": {"mode": "sweep"}},
])
def test_chunk_size_does_not_change_output(spec):
    """Same audio whether rendered in 1 s or 3.7 s chunks: no seams at chunk edges."""
    recipe = {"seed": 5, "layers": [spec]}
    a = _render_raw(recipe, 8, 1.0)
    b = _render_raw(recipe, 8, 3.7)
    np.testing.assert_allclose(a, b, atol=1e-9)


@pytest.mark.parametrize("theme", available_bases())
def test_every_base_renders_to_target(theme, tmp_path):
    recipe = random_recipe(11, theme)
    json.dumps(recipe)  # recipes must be plain JSON
    recipe["master"].update(fade_in_s=3, fade_out_s=3)
    out = tmp_path / f"{theme}.wav"
    report = engine.render(recipe, str(out), 40, progress=False)
    assert report["peak_dbfs"] <= -0.9
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-ss", "10", "-t", "25",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).astype(np.float64)
    if theme != "ocean":  # waves swing a lot over 25 s
        assert abs(loudness_lufs(x) - engine.DEFAULT_TARGET_LUFS) < 2.0


def test_same_seed_same_recipe():
    assert random_recipe(42) == random_recipe(42)
    assert random_recipe(42) != random_recipe(43)


def test_binaural_keeps_ears_separate():
    recipe = {"seed": 1, "layers": [{"type": "binaural", "params": {"carrier_hz": 200, "beat_hz": 4},
                                     "pan": {"mode": "circle", "width": 1}}]}
    x = _render_raw(recipe, 2, 1)
    spec_l = np.abs(np.fft.rfft(x[:, 0]))
    spec_r = np.abs(np.fft.rfft(x[:, 1]))
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    assert freqs[spec_l.argmax()] == pytest.approx(198, abs=1)
    assert freqs[spec_r.argmax()] == pytest.approx(202, abs=1)


def test_thunder_is_mostly_silent_with_events():
    th = layers.Thunder(np.random.default_rng(3), min_gap=20, max_gap=40)
    x = np.concatenate([th(SR * 10) for _ in range(12)])
    active = np.abs(x).max(axis=1) > 0.01
    assert 0.05 < active.mean() < 0.8


def test_sample_layer_loops_without_gaps(tmp_path):
    src = tmp_path / "rain" / "clip.wav"
    src.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=8:c=pink:a=0.3",
                    "-ac", "2", str(src)], check=True)
    layer = layers.Sample(np.random.default_rng(0), str(src), min_segment=3, max_segment=5, crossfade=1)
    x = np.concatenate([layer(SR) for _ in range(30)])
    win = SR // 10
    level = np.sqrt(np.mean(x[: len(x) // win * win].reshape(-1, win, 2) ** 2, axis=(1, 2)))
    assert level.min() > 0.4 * np.median(level)  # no dropouts at the joins

    picked = [random_recipe(seed, "rain", library=str(tmp_path)) for seed in range(10)]
    assert any(l["type"] == "sample" for r in picked for l in r["layers"])


def test_sidecar_written(tmp_path):
    out = tmp_path / "v.m4a"
    engine.render_with_sidecar(random_recipe(2, "fan"), str(out), 5, progress=False)
    side = json.loads((tmp_path / "v.json").read_text())
    assert side["recipe"]["meta"]["base"] == "fan"
    assert os.path.getsize(out) > 10_000


def _lib(tmp_path, *cats):
    for c in cats:
        d = tmp_path / c
        d.mkdir()
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=6:c=brown:a=0.2",
                        "-ac", "2", str(d / "a.wav")], check=True)
    return str(tmp_path)


def test_library_only_parts_need_the_library(tmp_path):
    assert "stream" not in available_bases()
    with pytest.raises(ValueError):
        random_recipe(1, "stream")
    lib = _lib(tmp_path, "stream", "owl")
    assert "stream" in available_bases(lib)
    r = random_recipe(1, "stream", library=lib, tertiaries=["owl"])
    assert r["meta"]["headline"].endswith("Owl")
    assert r["meta"]["sources"]


def test_four_tiers_and_headline():
    r = random_recipe(4, "rain", secondaries=["noise_bed", "wind"], tertiaries=["crickets"],
                      modifier="window", strength="gentle")
    m = r["meta"]
    assert (m["base"], m["modifier"], m["strength"]) == ("rain", "window", "gentle")
    assert m["secondaries"] == ["noise_bed", "wind"] and m["tertiaries"] == ["crickets"]
    assert m["headline"] == "Gentle Rain on the Window with Distant Wind and Crickets"
    assert m["combo"] == "rain/window+noise_bed+wind+crickets"
    assert r["layers"][0]["params"]["environment"] == "window" and r["layers"][0]["params"]["rain_mm_h"] <= 2.5
    levels = [l["level_db"] for l in r["layers"]]
    assert levels[0] == 0 and all(-22 <= v <= -6 for v in levels[1:])
    assert r["layers"][-1]["send"] > 0.5 and r["layers"][-1]["dry"] < 0.6  # night sounds sit far away
    assert 2700 <= m["tertiaries_until_s"] <= 3600  # sleep video: they stop within the hour
    assert r["layers"][-1]["gate"]["until_s"] == m["tertiaries_until_s"]


def test_study_videos_keep_their_tertiaries_all_video():
    r = random_recipe(4, "rain", tertiaries=["crickets"], video_type="study")
    assert r["meta"]["video_type"] == "study" and r["meta"]["tertiaries_until_s"] is None
    assert "until_s" not in r["layers"][-1]["gate"]


def test_modifiers_and_strengths_are_checked():
    with pytest.raises(ValueError):
        random_recipe(1, "rain", modifier="campfire")
    with pytest.raises(ValueError):
        random_recipe(1, "noise", modifier="pink", strength="deep")  # pink noise is soft or bright
    for seed in range(20):
        m = random_recipe(seed, "noise")["meta"]
        assert m["strength"] in BASES["noise"]["strengths_for"][m["modifier"]]


def test_bases_only_offer_known_parts():
    from sleepgen.recipes import SECONDARIES, TERTIARIES
    for spec in BASES.values():
        assert set(spec["secondaries"]) <= set(SECONDARIES)
        assert set(spec["tertiaries"]) <= set(TERTIARIES)
        assert spec["indoor"] is None or spec["indoor"] <= set(spec["modifiers"])
        for m in spec["modifiers"]:
            assert set(spec.get("strengths_for", {}).get(m, spec["strengths"])) <= set(spec["strengths"])


def test_scenes_fix_every_tier():
    from sleepgen.recipes import SCENES, available_scenes, scene_recipe, scene_status
    ready = available_scenes()
    assert {"rainy_study_window", "rainy_fireside", "beach_night"} <= set(ready)
    for name in ready:
        s, r = SCENES[name], scene_recipe(name, 3)
        m = r["meta"]
        assert (m["scene"], m["headline"], m["video_type"]) == (name, s["title"], s["type"])
        assert (m["base"], m["modifier"], m["strength"]) == (s["base"], s["modifier"], s["strength"])
        assert m["secondaries"] == s["secondaries"]
        assert m["tertiaries"] == [t for t in s["tertiaries"] if not t.endswith("?")]  # no library here
        json.dumps(r)
    assert "night_train" in " ".join(scene_status("sleeper_train"))
    with pytest.raises(ValueError):
        scene_recipe("sleeper_train")  # not built yet


def test_tertiaries_come_and_go_then_stop():
    spec = {"type": "crickets", "params": {}, "gate": {"on_s": [5, 5], "off_s": [10, 10], "start_s": 2,
                                                       "until_s": 60, "until_fade_s": 10}}
    x = _render_raw({"seed": 1, "layers": [spec]}, 80, 1)
    level = np.sqrt(np.mean(x.reshape(80, SR, 2) ** 2, axis=(1, 2)))
    assert level[:2].max() == 0                 # silent until start_s
    assert level[2:7].min() > 0                 # first burst
    assert level[8:16].max() == 0               # gap
    assert level[60:].max() == 0                # stopped for the rest of the night


def test_wind_and_crickets_are_unit_level():
    for kind in (layers.Wind, layers.Crickets):
        x = kind(np.random.default_rng(2))(SR * 20)
        assert 0.5 < np.sqrt(np.mean(x ** 2)) < 2


def test_reverb_has_no_seams_between_chunks():
    recipe = {"seed": 3, "master": {"reverb": {"rt60": 2.0}},
              "layers": [{"type": "noise", "params": {"color": "pink"}, "send": 0.5},
                         {"type": "crickets", "params": {}, "send": 0.8, "dry": 0.4}]}
    a = _render_raw(recipe, 8, 1.0)
    b = _render_raw(recipe, 8, 3.7)
    from sleepgen import gpu
    # On a GPU the convolution runs in float32 (rounding differs with the block size).
    np.testing.assert_allclose(a, b, atol=2e-5 if gpu.is_gpu() else 1e-8)


def test_leveler_eases_loud_parts_down_only():
    from sleepgen.dsp import Leveler
    rng = np.random.default_rng(0)
    quiet = rng.standard_normal((SR * 10, 2)) * 0.01
    loud = rng.standard_normal((SR * 10, 2)) * 0.2
    lev = Leveler(-26)
    out_q = lev(quiet)
    np.testing.assert_allclose(out_q, quiet)             # never turns quiet audio up or down
    out_l = lev(loud)
    assert np.std(out_l[-SR:]) < 0.6 * np.std(loud)       # loud stretch is eased down


def test_match_measures_and_eq():
    from sleepgen.dsp import MatchEQ
    from sleepgen.match import compare, match_eq, measure
    rng = np.random.default_rng(0)
    x = rng.standard_normal((SR * 12, 2))
    m = measure(x)
    assert compare(m, m)["overall"] == 100.0
    flat = MatchEQ([[100, 0], [1000, 0], [10000, 0]])
    y = np.concatenate([flat(x[i:i + SR]) for i in range(0, len(x), SR)])
    d = flat.delay
    np.testing.assert_allclose(y[d:], x[:-d], atol=2e-3)
    assert all(abs(g) < 1e-9 for _, g in match_eq(m, m))


# -- rain scene (physical, per-drop) ---------------------------------------------------

from sleepgen import rainphys as P  # noqa: E402
from sleepgen.dsp import rms  # noqa: E402
from sleepgen.scene import ENVIRONMENTS, RainScene  # noqa: E402
from sleepgen.surfaces import PLATE_MATERIALS, SHORT_L, make_surface  # noqa: E402


def _scene_out(env, chunk_s, seconds=3.0, seed=3, **kw):
    s = RainScene(np.random.default_rng(seed), environment=env, rain_mm_h=5.0, budget=600, **kw)
    n, chunk, out = int(seconds * SR), int(chunk_s * SR), []
    while n > 0:
        k = min(chunk, n)
        out.append(s(k))
        n -= k
    return np.concatenate(out)


@pytest.mark.parametrize("env", list(ENVIRONMENTS))
def test_rain_scene_is_chunk_invariant_and_level(env):
    """Each environment renders, has no seams at chunk edges, and comes out near unit level."""
    a = _scene_out(env, 1.0)
    b = _scene_out(env, 0.37)
    assert np.all(np.isfinite(a))
    np.testing.assert_allclose(a, b, atol=2e-4)
    assert 0.3 < rms(a) < 3.0
    # Stereo, not mono: the ears hear different drops at different times.
    assert np.corrcoef(a[:, 0], a[:, 1])[0, 1] < 0.95


def test_rain_scene_is_deterministic():
    # GPU sums aren't bit-identical run to run (summing order), hence the small tolerance.
    np.testing.assert_allclose(_scene_out("window", 1.0, 2.0, seed=9), _scene_out("window", 1.0, 2.0, seed=9),
                               atol=1e-4)
    assert not np.allclose(_scene_out("window", 1.0, 2.0, seed=9), _scene_out("window", 1.0, 2.0, seed=10))


def test_rain_scene_bed_stays_under_the_drops():
    """The diffuse field never outweighs the individually heard drops (that is what reads as static)."""
    for env in ("forest", "roof"):
        s = RainScene(np.random.default_rng(1), environment=env, rain_mm_h=6.0, budget=600, bed_db=-6.0)
        if s.diffuse is None:
            continue
        twin = RainScene(np.random.default_rng(1), environment=env, rain_mm_h=6.0, budget=600, calibrate=False)
        twin.diffuse, twin.room = None, None
        ind = rms(twin(SR * 3))
        bed = float(np.sqrt(np.sum(s.diffuse.h ** 2))) * s.diffuse_gain
        assert bed <= 10 ** (-6 / 20) * ind * 1.6


@pytest.mark.parametrize("kind", ["water", "water_drip", "leaf", "ground", "tile", *PLATE_MATERIALS])
def test_every_surface_gives_sane_modes(kind):
    rng = np.random.default_rng(4)
    surf = make_surface(kind, rng, (3.0, 2.0))
    d = P.sample_diameters(rng, 50, 5.0, P.D_MIN, P.D_MAX)
    v = P.fall_velocity(d, 10.0)
    uv = rng.random((50, 2))
    m = surf.voice(rng, d, v, uv)
    f, tau, amp = m.f, m.tau, m.amp
    assert f.shape == tau.shape == amp.shape and f.shape[0] == 50
    assert np.all(np.isfinite(f)) and np.all(np.isfinite(amp)) and np.all(np.isfinite(tau))
    assert np.all(f > 0) and np.all(f < SR / 2)
    assert np.all(tau > 0)
    # Every mode has died away (-40 dB) inside the window rendered for each drop.
    assert np.all(tau * 4.6 * SR <= surf.L * 1.001)
    assert np.all(tau[:, : m.n_short] * 4.6 * SR <= SHORT_L * 1.001)


def test_rain_physics_basics():
    # Bigger drops fall faster and hit harder; heavier rain has more big drops.
    v = P.terminal_velocity(np.array([0.5, 1.0, 2.0, 4.0]))
    assert np.all(np.diff(v) > 0) and 8.0 < v[-1] < 10.0
    assert P.mp_lambda(10.0) < P.mp_lambda(1.0)
    # A drip from a 2 m branch is slower than terminal velocity.
    assert P.fall_velocity(np.array([4.0]), 2.0)[0] < P.terminal_velocity(np.array([4.0]))[0]
    assert P.minnaert_hz(1.0) == pytest.approx(3260, rel=0.01)  # 1 mm bubble radius


# -- fire (physical) --------------------------------------------------------------------

from sleepgen.fire import FIRE_ENVIRONMENTS, FireScene  # noqa: E402


def _fire_out(env, chunk_s, seconds=4.0, seed=3, **kw):
    s = FireScene(np.random.default_rng(seed), environment=env, budget=600, **kw)
    n, chunk, out = int(seconds * SR), int(chunk_s * SR), []
    while n > 0:
        k = min(chunk, n)
        out.append(s(k))
        n -= k
    return np.concatenate(out)


@pytest.mark.parametrize("env", list(FIRE_ENVIRONMENTS))
def test_fire_is_chunk_invariant_level_and_sleep_safe(env):
    a = _fire_out(env, 1.0, 6.0)
    b = _fire_out(env, 0.37, 6.0)
    assert np.all(np.isfinite(a))
    np.testing.assert_allclose(a, b, atol=2e-4)
    assert 0.3 < rms(a) < 3.0
    assert np.corrcoef(a[:, 0], a[:, 1])[0, 1] < 0.9
    # No crackle may jump far out of the bed. Sample peaks stay within crest_db (20 dB) of
    # the last couple of seconds' level (a 6 s window can sit a few dB under that)...
    assert 20 * np.log10(np.abs(a).max() / rms(a)) < 24.0
    # ...and what the ear hears as loudness (10 ms) never jumps far over the average.
    ms = np.mean(a[: len(a) // 480 * 480] ** 2, axis=1).reshape(-1, 480).mean(axis=1)
    assert 10 * np.log10(ms.max() / np.mean(a ** 2)) < 13.0
    # ...but they are there: strong crackles stand well clear of the bed.
    assert 20 * np.log10(np.percentile(np.abs(a), 99.99) / rms(a)) > 10


def test_fire_cracks_stand_clear_of_a_quiet_bed():
    """Heard as a calm fire with clear cracks now and then, not as static, wind or constant
    crackling: about one crack a second stands well clear of the bed, and the ember ticks
    and hiss stay far down."""
    for env in ("campfire", "fireplace"):
        parts = {}
        for keep in ("crackle", "fizz", "hiss", None):
            s = FireScene(np.random.default_rng(2), environment=env, budget=600)
            if keep:  # one part alone
                s.mute = {k for k in s.g if k != keep}
            s.limiter.threshold = np.inf
            parts[keep] = s(int(20 * SR))
        whole = parts[None]
        assert loudness_lufs(parts["fizz"]) < loudness_lufs(whole) - 8
        assert loudness_lufs(parts["hiss"]) < loudness_lufs(whole) - 10
        c, bed = parts["crackle"], whole - parts["crackle"]
        ms = np.mean(c[: len(c) // 480 * 480] ** 2, axis=1).reshape(-1, 480).mean(axis=1)  # 10 ms
        loud = ms > np.mean(bed ** 2) * 10 ** 0.6  # 6 dB over the bed
        idx = np.flatnonzero(loud & ~np.r_[False, loud[:-1]])
        cracks = idx[np.r_[True, np.diff(idx) > 5]]  # onsets 50 ms apart are separate cracks
        assert 0.3 < len(cracks) / 20 < 2.0
        assert np.median([ms[i:i + 3].max() for i in cracks]) > np.mean(bed ** 2) * 10 ** 0.75


def test_wood_stove_survives_ticks_and_settling_together():
    """A settling log and the stove's iron ticks waiting to be rendered at the same time
    (different voices) once crashed the render; over a 10 h stove video that is near certain."""
    s = FireScene(np.random.default_rng(1), environment="wood_stove", budget=600)
    s.settle_gap, s.tick_gap = 1.5, 1.0
    for _ in range(12):
        assert np.all(np.isfinite(s(SR)))


def test_fire_cracks_have_no_pitched_ring():
    """A pitched ring in the low treble, repeated through a crack's sputter, is how bubbling
    liquid sounds: fire v2 had one and was heard as "wet globs". Below 4 kHz every mode of
    a crack is broad (low Q) and gone within a couple of milliseconds."""
    from sleepgen.fire import crack_colour, grain_modes, pop_modes

    rng = np.random.default_rng(0)
    for bright in (0.9, 1.1):
        a = rng.uniform(0.1, 2.5, 3000)
        fc = crack_colour(rng, a, bright)
        for m in (pop_modes(rng, a, bright, fc), grain_modes(rng, a, fc), pop_modes(rng, a, bright)):
            low = (m.f < 4000) & (m.amp != 0)
            assert np.all(np.pi * m.f[low] * m.tau[low] < 5.0)
            assert np.all(m.tau[low] < 1.5e-3)


def test_peak_limiter_holds_its_limit_and_ignores_chunking():
    from sleepgen.dsp import PeakLimiter

    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.3, (SR * 5, 2)) * np.linspace(1, 0.3, SR * 5)[:, None]
    for t in rng.integers(0, SR * 5 - 300, 60):
        x[t:t + 200] += rng.normal(0, 1, (200, 2)) * np.exp(-np.arange(200) / 40)[:, None] * rng.uniform(1, 8)

    def run(chunk, **kw):
        lim, out = PeakLimiter(4.0, **kw), []
        for i in range(0, len(x), chunk):
            out.append(lim(x[i:i + chunk]))
        return np.concatenate(out)

    from scipy.ndimage import maximum_filter1d

    d = 2 * PeakLimiter(4.0).W  # the output is delayed by this many samples
    calm = maximum_filter1d(np.abs(x).max(axis=1), 4 * d + 1)[:-d] < 1.0  # no peak anywhere near
    assert calm.sum() > SR // 10
    for kw in ({}, {"relative_s": 1.0}):
        a = run(SR, **kw)
        np.testing.assert_allclose(a, run(7777, **kw), atol=1e-12)
        assert np.abs(a).max() <= 4.0 + 1e-9
        # Away from the peaks nothing changes.
        np.testing.assert_allclose(a[d:][calm], x[:-d][calm], atol=1e-12)
    # Following the recent level, it holds a lull's pops lower than the fixed limit does.
    assert np.abs(run(SR, relative_s=1.0)[-SR:]).max() < np.abs(run(SR)[-SR:]).max()


def test_fire_is_deterministic_and_woods_differ():
    np.testing.assert_allclose(_fire_out("campfire", 1.0, 2.0, seed=4), _fire_out("campfire", 1.0, 2.0, seed=4),
                               atol=1e-4)
    soft = FireScene(np.random.default_rng(1), environment="campfire", wood="softwood", budget=600)
    hard = FireScene(np.random.default_rng(1), environment="campfire", wood="hardwood", budget=600)
    assert soft.crackle_rate > hard.crackle_rate


def test_fire_recipes_fit_the_setting():
    for seed in range(40):
        r = random_recipe(seed, "fire")
        env = r["layers"][0]["params"]["environment"]
        assert r["layers"][0]["type"] == "firescene"
        if FIRE_ENVIRONMENTS[env]["outdoor"]:
            assert "light_rain" not in r["meta"]["secondaries"]
        else:
            assert not set(r["meta"]["tertiaries"]) & {"crickets", "owl", "frogs"}
        r = random_recipe(seed, "rain")
        if r["layers"][0]["params"]["environment"] in ("lake", "forest", "tent"):
            assert "fire" not in r["meta"]["secondaries"]


def test_filter_bank_matches_direct_copies():
    """The FFT filter bank gives the same sum as copying each impulse's response in place,
    across block edges, for per-impulse ears (pools) and fixed per-panel ears (sheets)."""
    import torch
    from sleepgen import gpu
    from sleepgen.scene import FilterBank
    rng = np.random.default_rng(0)
    dev = gpu.device()
    P_, K, L, N, Q = 3, 4, 700, 60000, 400
    waves = rng.standard_normal((P_ * K, L)).astype(np.float32)
    wt = torch.as_tensor(waves, device=dev)
    member = rng.integers(0, P_ * K, Q)
    tol = 2e-4 if gpu.is_gpu() else 2e-5

    # Per-impulse ears.
    pos = rng.integers(0, N, (2, Q))
    amp = rng.standard_normal((2, Q))
    buf = torch.zeros(2, N + FilterBank(wt, dev).span + 64, device=dev)
    FilterBank(wt, dev).render(buf, pos, member, amp)
    ref = np.zeros((2, buf.shape[1]))
    for e in range(2):
        for q in range(Q):
            ref[e, pos[e, q]:pos[e, q] + L] += amp[e, q] * waves[member[q]]
    np.testing.assert_allclose(buf.cpu().numpy(), ref, atol=tol * np.abs(ref).max())

    # Fixed gain per ear for each resonance and a delay per ear for each group of K.
    gains = rng.uniform(0.2, 1.0, (P_, 2, K))
    delays = rng.integers(0, 30, (2, P_))
    fb = FilterBank(wt, dev, gains, delays)
    p1 = rng.integers(0, N, (1, Q))
    a1 = rng.standard_normal((1, Q))
    buf = torch.zeros(2, N + fb.span + 64, device=dev)
    fb.render(buf, p1, member, a1)
    ref = np.zeros((2, buf.shape[1]))
    for q in range(Q):
        g, k = divmod(member[q], K)
        for e in range(2):
            s = p1[0, q] + delays[e, g]
            ref[e, s:s + L] += a1[0, q] * gains[g, e, k] * waves[member[q]]
    np.testing.assert_allclose(buf.cpu().numpy(), ref, atol=tol * np.abs(ref).max())


def test_rain_pool_paths_agree():
    """Drops copied from the pool and drops rendered through the filter bank sound the same
    (same level and spectrum per band), so the faster path can be chosen freely."""
    from scipy import signal
    from sleepgen import gpu
    from sleepgen.scene import RainScene

    def bands(force_fft):
        old = gpu.scatter_rate
        gpu.scatter_rate = (lambda: 1.0) if force_fft else (lambda: 1e30)
        try:
            s = RainScene(np.random.default_rng(4), environment="forest", rain_mm_h=4, budget=1500, calibrate=False)
        finally:
            gpu.scatter_rate = old
        s.diffuse = None
        s.room = None
        x = s(SR * 6)
        f, p = signal.welch(x.mean(1), SR, nperseg=4096)
        return np.array([10 * np.log10(p[(f > b / 1.41) & (f < b * 1.41)].mean()) for b in (250, 1000, 4000)])

    np.testing.assert_allclose(bands(True), bands(False), atol=1.5)


# -- study scenes: desk sounds, candle, level matching, image credit ---------------------

from sleepgen import desk  # noqa: E402
from sleepgen.dsp import rms  # noqa: E402


@pytest.mark.parametrize("cls,kw", [
    (desk.PageTurns, {"mean_gap": 6, "paper": "book"}),
    (desk.PageTurns, {"mean_gap": 6, "paper": "notebook", "flurry": 0.5}),
    (desk.Pencil, {"activity": 0.5, "surface": "pad"}),
    (desk.Pencil, {"activity": 0.5, "surface": "desk"}),
])
def test_desk_sounds_are_gentle_events_whatever_the_chunk_size(cls, kw):
    one, other = cls(np.random.default_rng(2), **kw), cls(np.random.default_rng(2), **kw)
    a = np.concatenate([one(SR) for _ in range(40)])
    b = np.concatenate([other(int(0.37 * SR)) for _ in range(int(40 / 0.37) + 1)])[: len(a)]
    assert np.all(np.isfinite(a))
    np.testing.assert_allclose(a, b, atol=1e-12)
    win = SR // 100
    ms = np.mean(a[: len(a) // win * win] ** 2, axis=1).reshape(-1, win).mean(axis=1)
    assert 0.2 < np.mean(ms < 1e-10) < 0.97  # silent between events
    loud = ms[ms > ms.max() * 0.01]
    assert 0.5 < np.sqrt(loud.mean()) < 2.0  # about unit RMS while sounding
    # No 10 ms burst far over the rest of it: a page turn is a rustle, never a bang (v1's landing
    # was a slap 17 dB over the rest of the turn and was heard as "loud bangs").
    assert 10 * np.log10(ms.max() / loud.mean()) < 12
    assert 20 * np.log10(np.abs(a).max() / np.sqrt(loud.mean())) < 24  # and no sharp clicks
    # One source on the desk, heard by both ears a fraction of a millisecond apart.
    lags = range(-48, 49)
    xc = [np.dot(a[48:-48, 0], np.roll(a[:, 1], k)[48:-48]) for k in lags]
    assert max(xc) / np.sqrt(np.dot(a[:, 0], a[:, 0]) * np.dot(a[:, 1], a[:, 1])) > 0.6


def test_a_page_turn_swells_and_fades_without_a_sudden_peak():
    """The loudest moment of a turn is in its rustle, and no 10 ms jumps far over the 50 ms
    before it (a slap on landing did, in v1)."""
    win = SR // 100
    for paper in ("book", "notebook"):
        layer = desk.PageTurns(np.random.default_rng(7), paper=paper)
        for _ in range(20):
            y = layer._turn()
            ms = np.mean(y[: len(y) // win * win].reshape(-1, win) ** 2, axis=1) + 1e-20
            level = 10 * np.log10(ms / ms.max())
            before = np.array([level[max(0, i - 5):i].max() if i else -120 for i in range(len(level))])
            within = (level > -20) & (before > -20)  # the turn's first soft onset out of silence is fine
            within[:5] = False
            assert np.all((level - before)[within] < 9)


def test_paper_friction_is_brighter_and_louder_when_faster():
    """The paper's surface is read out at the sliding speed, as with a real pencil."""
    d = desk._Desk(np.random.default_rng(1))

    def centroid_and_level(v):
        x = d.friction(d.tex_graphite, np.full(SR, v), np.ones(SR))
        f, p = np.fft.rfftfreq(SR, 1 / SR), np.abs(np.fft.rfft(x)) ** 2
        return np.sum(f * p) / np.sum(p), rms(x)

    (c1, r1), (c2, r2) = centroid_and_level(0.02), centroid_and_level(0.08)
    assert c2 > 1.5 * c1 and r2 > 1.5 * r1


def test_study_parts_only_in_study_videos_and_indoors():
    desk_parts = {"page_turns", "pencil"}
    seen = False
    for seed in range(40):
        assert not desk_parts & set(random_recipe(seed, "rain")["meta"]["tertiaries"])  # never in sleep videos
        m = random_recipe(seed, "rain", video_type="study")["meta"]
        seen |= bool(desk_parts & set(m["tertiaries"]))
        if m["modifier"] in ("lake", "forest", "tent"):
            assert not desk_parts & set(m["tertiaries"]) and "candle" not in m["secondaries"]
    assert seen
    r = random_recipe(1, "fire", modifier="candle")
    assert r["layers"][0]["params"]["wood"] == "wick" and r["meta"]["base_title"] == "Crackling Candle"


def test_layer_levels_are_measured_so_they_mean_the_same_for_every_seed():
    """A layer's own level can miss unit RMS by several dB (rain varies with the scene drawn),
    which would make a secondary's level_db mean something different in every video."""
    raw, voiced = [], []
    for seed in (1, 4):
        recipe = {"seed": seed, "layers": [{"type": "rainscene", "params": {"environment": "window",
                                                                             "rain_mm_h": 2.0}}]}
        v = engine.build_voices(recipe)[0]
        voiced.append(20 * np.log10(rms(v(SR * 25))))
        raw.append(20 * np.log10(1 / v.norm))
    assert all(abs(x) < 1.0 for x in voiced)
    assert all(np.isfinite(raw))


IMAGE = {"source": "unsplash", "photographer": "Jane Doe", "photographer_url": "https://unsplash.com/@janedoe",
         "photo_url": "https://unsplash.com/photos/abc123", "fetched": "2026-11-20"}


def test_description_always_credits_the_image_owner(tmp_path):
    from sleepgen.__main__ import main
    from sleepgen.describe import MissingCredit, video_metadata
    from sleepgen.recipes import scene_recipe
    r = scene_recipe("rainy_study_window", 1)
    with pytest.raises(MissingCredit):
        video_metadata(r, 8)
    for bad in ({**IMAGE, "photographer": " "}, {k: v for k, v in IMAGE.items() if k != "photo_url"},
                {**IMAGE, "source": "google images"}, {**IMAGE, "photographer_url": "janedoe"}):
        r["image"] = bad
        with pytest.raises(MissingCredit):
            video_metadata(r, 8)
    path = tmp_path / "r.json"
    path.write_text(json.dumps(r))
    assert main(["describe", str(path)]) == 2  # the command line refuses too
    r["image"] = IMAGE
    m = video_metadata(r, 8)
    assert "Background photo by Jane Doe on Unsplash: https://unsplash.com/photos/abc123" in m["description"]
    assert m["description"].rstrip().endswith(IMAGE["photographer_url"])
    assert m["title"] == "Studying by a Rainy Window · 8 Hours" and len(m["title"]) <= 100
    assert "pencil writing" in m["tags"]



# ------------------------------------------------------------------ tuning against recordings

def _burst(rng, dur=0.3, ring=None, click=None):
    """A soft noise burst (a stand-in event), optionally with a ringing tone or a sharp click."""
    from scipy import signal as sg
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.sin(np.pi * t / dur) ** 2
    x = sg.sosfilt(sg.butter(2, [500, 6000], "bandpass", fs=SR, output="sos"), rng.standard_normal(n)) * env
    x /= np.sqrt(np.mean(x ** 2))
    if ring:
        x += 1.5 * np.sin(2 * np.pi * ring * t) * env
    if click:
        i = n // 3
        x[i:i + 96] += 30 * np.exp(-np.arange(96) / 20) * rng.choice([-1, 1], 96)
    return x


def test_cutting_finds_each_event_and_the_room_tone_between():
    from sleepgen import eventmatch as em
    rng = np.random.default_rng(3)
    parts = []
    for _ in range(4):
        parts += [np.zeros(int(1.5 * SR)), 0.1 * _burst(rng, rng.uniform(0.2, 0.6))]
    x = np.concatenate(parts + [np.zeros(SR)])
    x += 1e-4 * rng.standard_normal(len(x))
    events = em.segment(x)
    assert len(events) == 4
    assert all(0.15 * SR < len(e) < 0.8 * SR for e in events)
    room = em.room_noise(x)
    assert len(room) > 2 * SR and np.sqrt(np.mean(room ** 2)) < 3e-4


def test_measures_catch_ringing_bangs_and_dense_crackle():
    """Each failure Thomas heard moves its own measure: a ringing tone ("metal") the ring
    measures, a sharp click ("bang") crest and jump, a denser crackle ("ripping") the texture."""
    from sleepgen import eventmatch as em
    rng = np.random.default_rng(1)
    soft = em.features(_burst(rng))
    metal = em.features(_burst(rng, ring=3100))
    bang = em.features(_burst(rng, click=True))
    assert metal["ring_max"] > soft["ring_max"] + 6
    assert bang["jump"] > soft["jump"] + 6 and bang["crest"] > soft["crest"] + 6

    def crackle(rate):
        n = SR // 2
        imp = (rng.random(n) < rate / SR) * rng.choice([-1.0, 1.0], n)
        return np.convolve(imp, np.exp(-np.arange(48) / 10) * rng.standard_normal(48))[:n] \
            * np.sin(np.pi * np.arange(n) / n) ** 2
    assert em.features(crackle(2000))["micro_rate"] != pytest.approx(em.features(crackle(60))["micro_rate"], abs=0.5)


def test_score_prefers_the_settings_the_references_came_from():
    from sleepgen import eventmatch as em
    truth = dict(em.defaults("page_turns"), rustle=60, air=0.45, crackle_ms=2.0, swing=0.3, flap_level=0.12,
                 rustle_level=0.05)
    ref = em.Reference(em.render("page_turns", truth, 10, 99))
    same = em.evaluate("page_turns", truth, ref)
    other = em.evaluate("page_turns", em.defaults("page_turns"), ref)
    assert same["distance"] < 0.6 * other["distance"]
    assert same["tell_apart"] < other["tell_apart"]


def test_the_search_finds_a_minimum_in_the_unit_cube():
    from sleepgen.eventmatch import SepCMA
    target = np.linspace(0.2, 0.8, 8)
    es = SepCMA(np.full(8, 0.5), sigma=0.25, popsize=16, seed=2)
    for _ in range(60):
        X = es.ask()
        es.tell(np.sum((np.clip(X, 0, 1) - target) ** 2, axis=1) + np.sum((X - np.clip(X, 0, 1)) ** 2, axis=1))
    assert np.max(np.abs(es.m - target)) < 0.03


def test_picks_shift_the_weights_and_decide_when_it_is_done():
    from sleepgen import eventmatch as em
    zero = {g: 0.0 for g in em.GROUPS}
    devs = {"c1": dict(zero, texture=2.0, tone=0.5), "c2": dict(zero, ring=1.5), "real": zero}
    picks = [{"a": "real", "b": "c1", "choice": "a"}, {"a": "c1", "b": "real", "choice": "b"},
             {"a": "c2", "b": "real", "choice": "same"}]
    w = em.reweight({}, picks, devs)
    assert w["texture"] > w["tone"] > w["shape"] and w["ring"] == pytest.approx(w["shape"])
    v = em.verdict(picks)
    assert v["real_beats"]["c1"] == 1.0 and v["real_beats"]["c2"] == 0.5 and v["best"] == "c2" and v["done"]
    assert not em.verdict(picks[:2])["done"]


def test_listening_page_saves_picks_and_keeps_the_answers_hidden(tmp_path):
    import threading
    import urllib.error
    import urllib.request
    from sleepgen.listen import load_picks, make_server
    d = tmp_path / "listen" / "clips"
    d.mkdir(parents=True)
    (d / "0a1b2c.wav").write_bytes(b"RIFF....")
    trials = [{"id": 1, "a": "real", "b": "c1", "a_file": "9f8e7d.wav", "b_file": "0a1b2c.wav"},
              {"id": 2, "a": "c1", "b": "c2", "a_file": "123456.wav", "b_file": "abcdef.wav"}]
    (tmp_path / "listen" / "trials.json").write_text(json.dumps({"question": "Which?", "trials": trials}))
    srv = make_server(str(tmp_path), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        public = json.loads(op.open(base + "/trials.json").read())
        assert not {"real", "c1", "c2"} & set(json.dumps(public).replace('"', " ").split())
        assert public["trials"][0]["a_file"] == "9f8e7d.wav"

        def post(obj):
            req = urllib.request.Request(base + "/pick", data=json.dumps(obj).encode())
            return op.open(req).read()
        post({"trial": 1, "choice": "b"})
        post({"trial": 1, "choice": "a"})  # changed their mind: replaces the first pick
        with pytest.raises(urllib.error.HTTPError):
            post({"trial": 2, "choice": "maybe"})
        with pytest.raises(urllib.error.HTTPError):
            op.open(base + "/clips/..%2Ftrials.json")
        assert op.open(base + "/clips/0a1b2c.wav").read() == b"RIFF...."
    finally:
        srv.shutdown()
    picks = load_picks(str(tmp_path))
    assert [(p["a"], p["b"], p["choice"]) for p in picks] == [("real", "c1", "a")]


def test_reference_fetch_keeps_only_cc0_and_records_who_made_it(tmp_path):
    import io
    from sleepgen import refs
    results = {"results": [
        {"id": 1, "name": "page turn", "username": "alice", "license": "http://creativecommons.org/publicdomain/zero/1.0/",
         "url": "https://freesound.org/s/1/", "duration": 1.2, "previews": {"preview-hq-mp3": "https://cdn/p1.mp3"}},
        {"id": 2, "name": "book", "username": "bob", "license": "http://creativecommons.org/licenses/by/4.0/",
         "url": "https://freesound.org/s/2/", "duration": 2.0, "previews": {"preview-hq-mp3": "https://cdn/p2.mp3"}},
    ]}
    asked = []

    def opener(req, timeout=60):
        asked.append(req.full_url)
        body = json.dumps(results).encode() if "apiv2" in req.full_url else b"MP3DATA" * 200
        return io.BytesIO(body)
    got = refs.fetch("page turn", str(tmp_path), n=5, key="SECRETKEY", opener=opener, log=lambda *_: None)
    assert [s["id"] for s in got] == [1] and got[0]["author"] == "alice"
    assert (tmp_path / "freesound_1.mp3").read_bytes() == b"MP3DATA" * 200 and not (tmp_path / "freesound_2.mp3").exists()
    assert "SECRETKEY" not in (tmp_path / "sources.json").read_text()
    assert 'Creative+Commons+0' in asked[0] or "Creative%20Commons%200" in asked[0]


def test_page_turn_settings_can_be_overridden_for_tuning():
    from sleepgen import desk
    with pytest.raises(ValueError):
        desk.PageTurns(np.random.default_rng(1), shape={"wobble": 1.0})
    a = desk.PageTurns(np.random.default_rng(1), flurry=0, azimuth=0).turn()
    b = desk.PageTurns(np.random.default_rng(1), flurry=0, azimuth=0, shape={"flap_level": 0.2}).turn()
    assert a.ndim == 1 and np.isfinite(a).all() and not np.allclose(a[: len(b)], b[: len(a)])


def test_the_automatic_listener_can_veto_a_candidate(tmp_path):
    """When the recognition model hears a known failure, the candidate's score pays for it."""
    from sleepgen import eventmatch as em

    class Hears:
        def judge(self, events, ref_good=None):
            return {"good": 0.1, "heard": {"fabric ripping": len(events)}, "fails": 1.0, "penalty": 0.7}
    truth = dict(em.defaults("page_turns"), air=0.45, rustle_level=0.05)
    ref = em.Reference(em.render("page_turns", truth, 6, 99))
    top = em.tune("page_turns", ref, str(tmp_path), rounds=1, population=4, n_events=4, listener=Hears(),
                  log=lambda *_: None)
    s = top[0][1]
    assert s["total"] == pytest.approx(s["distance"] + 2.4) and s["listener"]["heard"] == {"fabric ripping": 4}
    assert json.loads((tmp_path / "best.json").read_text())["top"][0]["score"]["listener"]["fails"] == 1.0


def test_commons_fetch_needs_no_key_and_keeps_only_public_domain(tmp_path, monkeypatch):
    import io
    from sleepgen import refs
    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    monkeypatch.setattr(refs, "api_key", lambda explicit=None, env_file=".env": None)
    pages = {"query": {"pages": [
        {"pageid": 11, "index": 2, "title": "File:Page turn.ogg", "imageinfo": [{
            "url": "https://upload.wikimedia.org/a/Page_turn.ogg", "descriptionurl": "https://commons.wikimedia.org/wiki/File:Page_turn.ogg",
            "mime": "application/ogg", "size": 40000,
            "extmetadata": {"License": {"value": "cc0"}, "LicenseShortName": {"value": "CC0"},
                            "Artist": {"value": '<a href="//commons.wikimedia.org/wiki/User:Ann">Ann</a>'}}}]},
        {"pageid": 12, "index": 1, "title": "File:Book.ogg", "imageinfo": [{
            "url": "https://upload.wikimedia.org/b/Book.ogg", "descriptionurl": "https://commons.wikimedia.org/wiki/File:Book.ogg",
            "mime": "application/ogg", "size": 40000,
            "extmetadata": {"License": {"value": "cc-by-sa-4.0"}, "LicenseShortName": {"value": "CC BY-SA 4.0"}}}]},
    ]}}

    def opener(req, timeout=60):
        return io.BytesIO(json.dumps(pages).encode() if "api.php" in req.full_url else b"OGGDATA" * 200)
    got = refs.fetch("page turn", str(tmp_path), n=5, opener=opener, log=lambda *_: None, sleep=lambda s: None)
    assert [(s["id"], s["author"], s["source"]) for s in got] == [("commons:11", "Ann", "commons")]
    assert (tmp_path / "commons_11.ogg").read_bytes() == b"OGGDATA" * 200
    again = refs.fetch("page turn", str(tmp_path), n=5, opener=opener, log=lambda *_: None, sleep=lambda s: None)
    assert len(again) == 1  # already have it: not fetched twice


def test_downloads_survive_rate_limits_and_failures(tmp_path):
    """Wikimedia answered 429 part way through on Thomas's PC: what was saved keeps its credit,
    a failed file leaves nothing behind, and a site that keeps saying 429 stops the run."""
    import io
    import urllib.error
    from sleepgen import refs
    waits = []

    def item(i):
        return {"id": f"x:{i}", "file": f"f{i}.ogg", "name": f"n{i}", "author": "a", "url": "u", "license": "CC0",
                "download": f"https://files/{i}"}

    def opener(req, timeout=60):
        i = int(req.full_url.rsplit("/", 1)[1])
        if i == 2:
            raise urllib.error.HTTPError(req.full_url, 404, "gone", {}, None)
        if i >= 4:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {"Retry-After": "5"}, None)
        return io.BytesIO(b"x" * 2000)
    got = refs._download_all([item(i) for i in range(1, 7)], str(tmp_path), "q", opener, lambda *_: None,
                             pause=3.0, sleep=waits.append)
    assert [s["id"] for s in got] == ["x:1", "x:3"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f1.ogg", "f3.ogg", "sources.json"]
    assert json.loads((tmp_path / "sources.json").read_text())[1]["query"] == "q"
    assert 5.0 in waits and 3.0 in waits  # waited as asked, and paused between files


def test_measures_cope_with_a_click_of_a_few_milliseconds():
    """A reference event whose loud part is shorter than 31 ms crashed `features` (Dec 6)."""
    import warnings
    from sleepgen import eventmatch as em
    rng = np.random.default_rng(0)
    for n in (48, 480, 1400):
        x = np.zeros(int(0.12 * SR))
        x[3000:3000 + n] = rng.standard_normal(n) * np.hanning(n)
        x += 1e-5 * rng.standard_normal(len(x))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isfinite(em._vector(em.features(x))[0]).all()


def test_one_long_recording_does_not_stand_for_all_the_references(tmp_path):
    from sleepgen import eventmatch as em
    rng = np.random.default_rng(4)
    for name, count in (("long", 20), ("short", 2)):
        parts = []
        for _ in range(count):
            parts += [np.zeros(int(1.0 * SR)), 0.1 * _burst(rng, 0.3)]
        x = np.concatenate(parts + [np.zeros(SR)])
        x += 1e-4 * rng.standard_normal(len(x))
        em.write_wav(str(tmp_path / f"{name}.wav"), x)
    ref = em.Reference.from_folder(str(tmp_path), per_file=8)
    files = [n.split("#")[0] for n in ref.names]
    assert files.count("long.wav") == 8 and files.count("short.wav") == 2
