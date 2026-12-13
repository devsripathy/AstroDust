"""Tests for Step 5a matchers: vectorised Cosine/Pearson/SAM, Hungarian peak-set, ShiftBroaden."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import convolve1d

from astrodust_spec.io import load_bundled_sample_library
from astrodust_spec.matching import (
    PeakSetMatcher,
    ReferenceLibraryCache,
    ShiftBroadenMatcher,
    VectorMatcher,
)
from astrodust_spec.matching.shift_broaden import _broadening_kernel
from astrodust_spec.preprocess import DenoiseStep, PreprocessPipeline, ResampleStep
from astrodust_spec.types import Peak, Spectrum


def test_reference_library_cache_and_self_match_vector(tmp_path: Path) -> None:
    refs = load_bundled_sample_library()
    pipe = PreprocessPipeline([ResampleStep(min_value=3.0, max_value=20.0, num_points=851)])
    cache = ReferenceLibraryCache(refs, pipeline=pipe, cache_dir=tmp_path / "lib_cache")
    axis, mat, mask_mat = cache.get_matrix()
    assert mat.shape == (6, 851)
    assert mask_mat.shape == (6, 851)
    assert (tmp_path / "lib_cache" / f"lib_{cache.cache_key()[:16]}.npz").is_file()

    # Different pipeline config must yield different cache key
    pipe2 = PreprocessPipeline([ResampleStep(min_value=3.0, max_value=20.0, num_points=425)])
    cache2 = ReferenceLibraryCache(refs, pipeline=pipe2)
    assert cache2.cache_key() != cache.cache_key()

    # Sanity check: synthetic reference matches itself at rank 1 with p_value=None
    target = refs[1]  # pah_cation_compact_synth
    for metric in ("cosine", "pearson", "sam"):
        matcher = VectorMatcher(metric=metric)  # type: ignore[arg-type]
        results = matcher.match(target, cache)
        assert len(results) == 6
        assert results[0].reference_name == target.name
        assert results[0].rank == 1
        assert results[0].p_value is None and results[0].q_value is None
        assert results[0].calibrated_score == pytest.approx(1.0, abs=1e-6)
        if metric == "sam":
            assert results[0].raw_score == pytest.approx(0.0, abs=1e-6)


def test_peak_set_matcher_hungarian_and_unmatched_penalty() -> None:
    refs = load_bundled_sample_library()
    matcher = PeakSetMatcher(position_tol=0.25, strong_band_rel_thresh=0.15, unmatched_penalty=0.5)

    obs_exact = [
        Peak(position=3.29, fwhm=0.06, area=0.1, amplitude=0.95, snr=50.0),
        Peak(position=6.22, fwhm=0.16, area=0.2, amplitude=0.45, snr=30.0),
        Peak(position=11.22, fwhm=0.18, area=0.4, amplitude=1.00, snr=60.0),
    ]
    ref_same = list(obs_exact)
    ref_extra_strong = [
        *obs_exact,
        Peak(position=15.0, fwhm=0.20, area=0.5, amplitude=1.0, snr=40.0),
    ]
    sc_exact, sh_exact, m_b, ur_b, _ = matcher.score_peak_sets(obs_exact, ref_same)
    sc_pen, _, _, ur_pen, _ = matcher.score_peak_sets(obs_exact, ref_extra_strong)
    assert sc_exact > sc_pen
    assert sh_exact == pytest.approx(0.0)
    assert len(m_b) == 3 and len(ur_b) == 0
    assert 15.0 in ur_pen

    # Synthetic self-match sanity check across bundled templates
    target = refs[0]  # pah_neutral_compact_synth
    res = matcher.match(target, refs)
    assert res[0].reference_name == target.name
    assert res[0].p_value is None


def test_shift_broaden_net_of_savgol_denoising_and_grid_recovery() -> None:
    """Verify ShiftBroadenMatcher recovers shift & net broadening after SavGol denoising."""
    refs = load_bundled_sample_library()
    target = refs[0]  # pah_neutral_compact_synth on 3..20 um, dx=0.02
    x = target.axis
    dx = float(np.median(np.diff(x)))

    # 1. Pure SavGol denoising (true_broadening == 0.0) + shift = +0.06 um
    shifted = np.interp(x - 0.06, x, target.flux, left=0.0, right=0.0)
    q_raw = Spectrum(axis=x, flux=shifted, name="shifted_sg")
    den_step = DenoiseStep(method="savgol", savgol_window=11, savgol_polyorder=3)
    q_sg = den_step.apply(q_raw)

    m_comp = ShiftBroadenMatcher(
        shift_max=0.20,
        broaden_grid=(0.0, 0.02, 0.04, 0.06, 0.08, 0.10),
        account_for_denoising=True,
    )
    res_comp = m_comp.match(q_sg, refs)
    assert res_comp[0].reference_name == target.name
    assert res_comp[0].shift == pytest.approx(0.06, abs=0.021)
    assert res_comp[0].broadening == pytest.approx(0.0, abs=0.021)
    assert res_comp[0].details["denoise_compensated"] is True

    # Without compensation on win=11 savgol, matcher absorbs smoothing into broadening
    m_uncomp = ShiftBroadenMatcher(
        shift_max=0.20,
        broaden_grid=(0.0, 0.02, 0.04, 0.06, 0.08, 0.10),
        account_for_denoising=False,
    )
    res_uncomp = m_uncomp.match(q_sg, refs)
    assert res_uncomp[0].broadening >= res_comp[0].broadening
    assert res_uncomp[0].details["denoise_compensated"] is False

    # 2. Grid of true (shift, broadening) + SavGol(win=9) denoising
    sg9 = DenoiseStep(method="savgol", savgol_window=9, savgol_polyorder=3)
    shift_errs: list[float] = []
    broad_errs: list[float] = []
    for sh_true in (-0.06, 0.0, 0.08):
        for b_true in (0.0, 0.04, 0.08):
            kern = _broadening_kernel(dx, b_true, "gaussian")
            y_b = target.flux if kern.size == 1 else convolve1d(target.flux, kern, mode="constant")
            y_sb = np.interp(x - sh_true, x, y_b, left=0.0, right=0.0)
            q = sg9.apply(Spectrum(axis=x, flux=y_sb, name="grid_probe"))
            top = m_comp.match(q, refs)[0]
            assert top.reference_name == target.name
            shift_errs.append(abs(top.shift - sh_true))
            broad_errs.append(abs(top.broadening - b_true))

    assert max(shift_errs) <= 0.025
    assert max(broad_errs) <= 0.025

    # 3. Penalty breaks shift/broadening degeneracy on exact unperturbed match
    self_top = m_comp.match(target, refs)[0]
    assert self_top.shift == pytest.approx(0.0)
    assert self_top.broadening == pytest.approx(0.0)
    n_expected = int(self_top.details["n_shifts"]) * int(self_top.details["n_broadenings"])
    assert self_top.details["n_grid_points"] == n_expected

    # 4. A7: Wavelet denoising history raises informative error when account_for_denoising=True
    q_wav = DenoiseStep(method="wavelet", n_mc=5).apply(q_raw)
    with pytest.raises(ValueError, match="cannot linearly compensate"):
        m_comp.match(q_wav, refs)
    res_wav_uncomp = m_uncomp.match(q_wav, refs)
    assert res_wav_uncomp[0].details["denoise_compensated"] is False
