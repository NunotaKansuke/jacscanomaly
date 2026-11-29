"""Host-search fitters backed by SingleLensFitter."""
from singlelensfitter.host_fitting import (
    FSPLFitter, FSPLParallaxFitter as _HostFSPLParallax,
    PSPLFitter, PSPLParallaxFitter as _HostPSPLParallax,
)
from singlelensfitter.fitters import _pspl_magnification, _solve_fs_fb_numpy

from singlelensfitter.auto_init import best_fit_over_seeds
from singlelensfitter.parallax_backend import _ParallaxFitter


class _ScreeningParallax:
    def _fit_prepared(self, evaluator, time, flux, ferr, q0, pspl_params=None,
                      observed_scale=None, keep=None):
        if q0 is not None or self.max_piE > 1:
            return super()._fit_prepared(evaluator, time, flux, ferr, q0, pspl_params,
                                         observed_scale, keep)

        def fit_start(seed):
            return self._fit_seed(evaluator, time, flux, ferr, seed, keep=keep)

        def automatic():
            return _ParallaxFitter._fit_prepared(self, evaluator, time, flux, ferr, None,
                                                  pspl_params, observed_scale, keep)

        if pspl_params is None:
            return automatic()
        # Finder also supplies an already fitted host as a nested candidate.
        self._last_fit = best_fit_over_seeds(
            lambda seed: automatic() if seed is None else fit_start(seed),
            (None, self.nested_seed(pspl_params)), "screening parallax")
        return self._last_fit


class PSPLParallaxFitter(_ScreeningParallax, _HostPSPLParallax):
    pass


class FSPLParallaxFitter(_ScreeningParallax, _HostFSPLParallax):
    pass


__all__ = ["PSPLFitter", "FSPLFitter", "PSPLParallaxFitter", "FSPLParallaxFitter"]
