"""Shared initialization functions using the host-search multistart policy."""
from singlelensfitter.auto_init import (
    SEED_MAX, SEED_TE_FACTORS, SEED_U0_FACTORS, T0_HINT_PEAKS_PER_TEMPLATE,
    T0_HINT_SPAN_FRACTION, T0_HINT_TE_COEFF, filter_pspl_fft_candidates,
    fspl_initial_guesses, pspl_initial_guesses, seed_family,
)
from singlelensfitter.host_fitting import automatic_seeds, best_fit_over_seeds
