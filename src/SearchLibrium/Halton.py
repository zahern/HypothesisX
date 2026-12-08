import numpy as np

try:
    from scipy.stats.qmc import Sobol
    _SOBOL_AVAILABLE = True
except ImportError:
    _SOBOL_AVAILABLE = False

import scipy.stats as ss


def _coerce_rng(rng, seed, what):
    """Return the random source to draw from: explicit, or one seeded by ``seed``.

    An unseeded source is never returned, because the draws would then follow
    process entropy and silently ignore ``Parameters(random_state=...)``.
    """
    if rng is not None:
        return rng
    if seed is None:
        raise ValueError(
            f"{what} needs an explicit rng or seed; drawing from an unseeded "
            "source would make the run unreproducible."
        )
    return np.random.default_rng(seed)


def _halton_seq_traditional(length, prime=3, drop=100, shuffled=False, rng=None,
                           seed=None):
    """Traditional Halton sequence based on prime numbers.

    This is the classic Halton sequence implementation used by searchlogit.
    Memory-efficient - creates a single array that is iteratively filled.
    """
    req_length = length + drop
    seq = np.zeros(req_length)
    seq_idx, t = 1, 1

    while seq_idx < req_length:
        d = 1.0 / (prime ** t)
        seq_size = seq_idx

        for i in range(1, prime):
            if seq_idx >= req_length:
                break
            max_seq = min(req_length - seq_idx, seq_size)
            seq[seq_idx: seq_idx + max_seq] = seq[:max_seq] + d * i
            seq_idx += max_seq

        t += 1

    seq = seq[drop: length + drop]
    if shuffled:
        _coerce_rng(rng, seed, "shuffled Halton draws").shuffle(seq)

    return seq


class HaltonSequence:
    """Legacy name — now uses scrambled Sobol under the hood."""
    def __init__(self, primes=None, drop=100, shuffled=False):
        self.drop = drop
        self.shuffled = shuffled

    def generate(self, sample_size, n_draws, n_vars, offset=0):
        return _sobol_generate(sample_size, n_draws, n_vars,
                               shuffled=self.shuffled, offset=offset)


class Halton:
    """Generate quasi-random draws using Halton or Sobol sequences.

    By default, uses traditional Halton sequences (compatible with searchlogit).
    Set use_sobol=True to use scrambled Sobol sequences instead.
    """

    def __init__(self, primes=None, drop=100, shuffled=False,
                 antithetic=False, use_sobol=False, seed=None, rng=None):
        self.primes = primes
        self.drop = drop
        self.shuffled = shuffled
        self.antithetic = antithetic
        self.use_sobol = use_sobol
        self.seed = seed
        self.rng = rng

        # Default primes for Halton sequence
        if self.primes is None:
            self.primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
                          53, 59, 61, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
                          113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
                          179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233,
                          239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293,
                          307, 311]

    def generate_draws(self, sample_size, n_draws, n_vars, offset=0):
        """Generate random draws for multiple variables.

        With ``antithetic=True`` the first ``ceil(n_draws / 2)`` draws are
        mirrored as ``1 - u`` and the bank truncated to exactly ``n_draws``; an
        odd ``n_draws`` leaves the middle column unpaired.
        """
        # Sobol must generate only the half it keeps: its points sit in a
        # power-of-two block, so generating n_draws and truncating would shift
        # every point.  The Halton path is person-major over one sequence, so
        # it must generate the full bank and mirror its first half.
        if self.use_sobol:
            count = (n_draws + 1) // 2 if self.antithetic else n_draws
            draws = _sobol_generate(
                sample_size, count, n_vars, shuffled=self.shuffled,
                seed=self.seed, rng=self.rng, offset=offset)
        else:
            draws = self._generate_halton_draws(
                sample_size, n_draws, n_vars, offset=offset)
        if self.antithetic:
            half = (n_draws + 1) // 2
            draws = np.concatenate(
                [draws[:, :, :half], 1.0 - draws[:, :, :half]], axis=2
            )[:, :, :n_draws]
        return draws

    def _generate_halton_draws(self, sample_size, n_draws, n_vars, offset=0):
        """Generate traditional Halton draws using different primes for each variable."""
        draws_list = []
        for i in range(n_vars):
            prime = self.primes[i % len(self.primes)]
            halton_seq = _halton_seq_traditional(
                offset * n_draws + sample_size * n_draws,
                prime=prime,
                drop=self.drop,
                shuffled=self.shuffled,
                rng=self.rng,
                seed=self.seed
            )[offset * n_draws:]
            draws_list.append(halton_seq.reshape(sample_size, n_draws))

        draws = np.stack(draws_list, axis=1)  # (sample_size, n_vars, n_draws)
        return draws


def _sobol_generate(sample_size, n_draws, n_vars, shuffled=False, seed=None,
                    rng=None, offset=0):
    """Generate scrambled Sobol (0,1) draws.

    Returns
    -------
    ndarray of shape (sample_size, n_vars, n_draws)
    """
    if _SOBOL_AVAILABLE and n_vars > 0:
        total = sample_size * n_draws
        # Round up to next power of 2 for best Sobol balance properties
        p2 = 1
        while p2 < total:
            p2 <<= 1
        sobol = Sobol(d=n_vars, scramble=True, seed=seed)
        if offset:
            sobol.fast_forward(offset * n_draws)
        flat = sobol.random(p2)[:total]  # (total, n_vars)
        draws = flat.reshape(sample_size, n_draws, n_vars).transpose(0, 2, 1)
    else:
        if n_vars > 0 and not _SOBOL_AVAILABLE:
            import warnings
            warnings.warn("scipy.stats.qmc.Sobol not available — falling back to uniform random")
        draws = _coerce_rng(rng, seed, "uniform Sobol fallback draws").uniform(
            size=(sample_size, n_vars, n_draws))

    if shuffled:
        # Shuffle each variable's draw column.  Reshaping to
        # (sample_size, -1) and shuffling permuted individuals, not draws
        # (and was a no-op for a single sample).
        source = _coerce_rng(rng, seed, "shuffled Sobol draws")
        for i in range(sample_size):
            for j in range(n_vars):
                source.shuffle(draws[i, j, :])

    return draws


class Draws:
    """Generate random or quasi-Monte Carlo draws using Sobol or Halton sequences.

    By default uses scrambled Sobol sequences (better low-discrepancy properties).
    Pass halton_opts={'use_sobol': False} to revert to traditional Halton sequences.
    """

    def __init__(self, k=0, halton_opts=None, rvdist=None, rvtransdist=None,
                 rng=None):
        self.k = k
        # DEFAULT: use_sobol=True (Sobol sequences show better convergence)
        # NOTE: Testing showed Sobol wins 3/4 cases with ~0.042 point average improvement
        opts = dict(halton_opts or {})
        if 'use_sobol' not in opts:
            opts['use_sobol'] = True  # Use Sobol sequences (better low-discrepancy properties)
        if rng is not None:
            # An explicit source (the run's generator) wins over any seed.
            opts['rng'] = rng
        self.rng = rng
        self.seed = opts.get('seed')
        self.halton = Halton(**opts)
        self.fn_generate_draws = self.halton.generate_draws
        self.rvdist = rvdist or ['n'] * k
        self.rvtransdist = rvtransdist or ['n'] * k

    def generate_draws(self, sample_size, n_draws, halton=True, offset=0):
        """Generate draws based on the chosen method."""
        if halton:
            draws = self.fn_generate_draws(
                sample_size, n_draws, self.k, offset=offset)
        else:
            draws = _coerce_rng(
                self.rng, self.seed,
                "uniform random draws (halton=False)").uniform(
                    size=(sample_size, self.k, n_draws))
        draws = self.evaluate_distribution(self.rvdist, draws)
        draws = np.atleast_3d(draws)
        return draws

    _PPF_CLIP = 1e-10

    def evaluate_distribution(self, distr, values):
        """Transform uniform values to the specified distribution."""
        for k, distr_k in enumerate(distr):
            if distr_k in ['n', 'ln', 'nln', 'tn']:
                u = np.clip(values[:, k, :], self._PPF_CLIP, 1.0 - self._PPF_CLIP)
                values[:, k, :] = ss.norm.ppf(u)
            elif distr_k == 't':
                values_k = values[:, k, :]
                values[:, k, :] = (np.sqrt(2 * values_k) - 1) * (values_k <= .5) + \
                                  (1 - np.sqrt(2 * (1 - values_k))) * (values_k > .5)
            elif distr_k == 'u':
                values[:, k, :] = 2 * values[:, k, :] - 1
        return values

    def apply_distribution(self, betas_random, index=None):
        index = index if index is not None else self.rvdist
        for k, distr in enumerate(index):
            if distr == 'ln':
                betas_random[:, k, :] = np.exp(
                    np.clip(betas_random[:, k, :], -50.0, 50.0))
            elif distr == 'nln':                                   # negative log-normal
                betas_random[:, k, :] = -np.exp(
                    np.clip(betas_random[:, k, :], -50.0, 50.0))
            elif distr == 'tn':
                # Folded normal (the convention used by the JAX/numba
                # likelihoods): both tails map to the positive axis.  The
                # old maximum(., 0) was a censored normal with an atom at
                # zero, so fitting and NumPy prediction described different
                # distributions.
                betas_random[:, k, :] = np.abs(betas_random[:, k, :])
        return betas_random
