"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
IMPLEMENTATION: MULTINOMIAL AND CONDITIONAL LOGIT MODEL 
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
from sklearn.preprocessing import RobustScaler
from addicty import  Dict
import os

"""
BACKGROUND - MULTINOMIAL LOGIT

The Multinomial Logit Model (MNL) is a statistical model used to analyze categorical
outcome variables with more than two categories. It is a type of regression model 
commonly used in fields such as economics, marketing, transportation planning, 
and social sciences to understand and predict choices among multiple alternatives.

Here's a breakdown of the Multinomial Logit Model:

Dependent Variable: The dependent variable Y represents the categorical outcome with J
categories or alternatives. For example, in a transportation mode choice scenario, the
categories could be car, bus, train, etc. Each individual or observation selects one 
of the available alternatives.

Independent Variables:  In the multinomial logit model, X refers to the data matrix 
of independent variables or predictors. These variables provide information that
influences the choice among the alternatives. These independent variables can be 
categorical or continuous and may represent attributes of the alternatives or 
characteristics of the decision-makers.

Each row of X corresponds to an observation or decision-maker in the dataset. 
For example, if modeling transportation mode choice, each row would represent 
a different traveler.

Each column of X represents a different independent variable or predictor.
These variables can include attributes of the alternatives being considered, 
characteristics of the decision-makers, interactions between variables, 
and other relevant factors.

Utility Function: The choice probability for each alternative is modeled using a 
utility function. The utility U<i,j> of alternative j for individual i is assumed 
to be a linear function of the independent variables:

U<i,j> = B<0,j> + B<1,j> * X<i,1> + B<2,j> * X<i,2> + ... + B<k,j> * X<i,k>

Where:
B<.,j> are the parameters (coefficients) associated with alternative j where . => 1..K
X<i,.> are the independent variables for individual i where . => 1..K
K is the number of independent variables

Choice Probability: The choice probability P<i,j> of individual i selecting alternative j 
is assumed as follows:

P<i,j> = e^U<i,j> /  sum(l=1..J, e^U<i,l>

The softmax function ensures that the choice probabilities sum up to 1 across all
alternatives for each individual.

Estimation: The parameters (coefficients) of the model (B<0,j>, B<1,j>, ... B<k,j>)
are estimated using maximum likelihood estimation (MLE) or other estimation techniques. 
The goal is to find the parameter values that maximize the likelihood of observing 
the actual choices made by individuals in the dataset.

The Multinomial Logit Model assumes independence of irrelevant alternatives (IIA), which means 
that the odds ratio between any two alternatives remains constant regardless of the presence 
of other alternatives. This assumption may not always hold in practice, and alternative 
models such as the Nested Logit Model and the Mixed Logit Model relax this assumption 
to allow for more flexible choice behavior.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

''' ----------------------------------------------------------- '''
'''  MAIN PARAMETERS:                                           '''
''' ----------------------------------------------------------- '''
# N : Number of choices
# J : Number of alternatives
# K : Number of variables (Kf: fixed (non-trans), Kr: random, Kftrans: fixed trans, Krtrans: random trans)

''' ---------------------------------------------------------- '''
''' UNUSED LIBRARIES                                                  '''
''' ---------------------------------------------------------- '''
#import logging

''' ---------------------------------------------------------- '''
''' LIBRARIES                                                  '''
''' ---------------------------------------------------------- '''



import numpy as np
import logging
from scipy.optimize import minimize
from scipy.special import logsumexp
from typing import Callable, Tuple
from scipy.optimize import OptimizeResult
import pandas as pd
try:
    from ._choice_model import DiscreteChoiceModel
    from .boxcox_functions import truncate
    from .boxcox_functions import boxcox_param_deriv, boxcox_transformation, truncate_lower
except ImportError:
    from _choice_model import DiscreteChoiceModel
    from boxcox_functions import truncate
    from boxcox_functions import boxcox_param_deriv, boxcox_transformation, truncate_lower



from contextlib import contextmanager
import time
import weakref
from collections import OrderedDict

@contextmanager
def timer(name="Code block"):
    """
    A context manager to measure execution time of a block of code.
    """
    start_time = time.time()
    yield  # Run the block of code inside the context
    end_time = time.time()
    #print(f"{name} executed in {end_time - start_time:.4f} seconds")

''' ---------------------------------------------------------- '''
''' CONSTANTS - BOUNDS ON NUMERICAL VALUES                     '''
''' ---------------------------------------------------------- '''
max_exp_val = 700
max_val, min_val = 1e+30, 1e-30

# Gradient infinity-norm below which a point counts as stationary even when
# the optimiser reported failure (see _accept_stationary_point).  Calibrated
# on TravelMode MNL fits: genuine convergences reach ~4e-8, SLSQP's
# "iteration/line-search limit" false negatives sit at ~1.7e-6, and fits that
# really did run out of iterations at ~1.2e-4, so 1e-5 splits the two with ~6x
# and ~12x margin.  It is a floor, not an override: a caller asking for a
# looser ``gtol`` gets its own tolerance instead.
_STATIONARITY_TOL = 1e-5

# The loglik gradient is a sum over cases, so it grows with the sample.  The
# same stationarity test on a per-case scale keeps the acceptance rule
# independent of N: 5e-9 per case is 1.05e-6 in total at the TravelMode size
# (N = 210) and 1.2e-4 at the ACDC2 size (N = 24000), where the absolute 1e-5
# floor alone would report a stationary fit as failed.
#
# Measured ``gtol_res / N`` on the two sides of this floor:
#   TravelMode (N = 210), converged              8.3e-11
#   TravelMode, 1 iteration                      2.7e-1
#   TravelMode, 3 iterations                     8.3e-4
#   ACDC2 (N = 24000), converged                 1.6e-10
#   ACDC2, 25 iterations (loglik 3e-4 too low)   3.8e-5
#   ACDC2 seed 6, stopped at 4.2e-5 in total     1.7e-9  (accepted here)
# The nearest fit that stopped short is 7.6e3 times the floor, so it stays a
# failed fit; tests/test_mnl_stationarity.py pins both sides of this rule.
_STATIONARITY_TOL_PER_CASE = 5e-9

''' ---------------------------------------------------------- '''
''' ERROR CHECKING AND LOGGING                                 '''
''' ---------------------------------------------------------- '''
#logger = logging.getLogger(__name__)

''' --------------------------------------------------------------------- '''
''' CLASS FOR MULTINOMIAL AND CONDITIONAL LOGIT MODELS                    '''
''' --------------------------------------------------------------------- '''
class MultinomialLogit(DiscreteChoiceModel):
# {
    __status__ = "STABLE"
    """ Docstring """

    # ===================
    # CLASS PARAMETERS
    # ===================
    """
    X:                  Input data for explanatory variables / long format / array-like / shape (n_samples, n_variables)
    y:                  Actual choice made / array-like / shape (n_samples,)
    varnames:           Names of explanatory variables / list / shape (n_variables,)
    alts:               List of alternative names or indexes / long format / array-like / shape (n_samples,)
    isvars:             Names of individual-specific variables in varnames / list
    transvars:          Names of variables to apply transformation on / list / default=None
    transformation:     Transformation to apply to transvars / string / default="boxcox"
    ids:                Identifiers for choice situations / long format / array-like / shape (n_samples,)
    weights:            Weights for the choice situations / long format / array-like / shape (n_variables,) 
                        / default=None
    avail:              Availability indicator of alternatives for the choices (1 => available, 0 otherwise)
                        / array-like / shape (n_samples,)
    base_alt:           Base alternative / int, float or str / default=None
    init_coeff:         Initial coefficients for estimation/ numpy array / shape (n_variables,) / default=None
    bool fit_intercept: Boolean indicator to include an intercept in the model / default=False
    int maxiter:        Maximum number of iterations / default=2000
    float ftol:         Tolerance for scipy.optimize.minimize termination / default=1e-5
    float gtol:         Tolerance for scipy.optimize.minimize(method="bfgs") termination - gradient norm / default=1e-5
    bool return_grad:   Flag to calculate the gradient in _loglik_and_gradient / default=True
    bool return_hess:   Flag to calculate the hessian in _loglik_and_gradient / default=True
    method:             Optimisation method for scipy.optimize.minimize / string / default="bfgs"
    bool scipy_optimisation : Flag to apply optimiser / default=False / When false use own bfgs method.
    dtype: optional numpy dtype (e.g. np.float32) for the stored design in setup();
        default None keeps caller dtype (float64). Opt-in memory saver for
        search-phase fits; finals should stay float64.
    Attribute bootstrap_reps: int, default 0. Set model.bootstrap_reps = N to
        run N bootstrap refits for SEs inside the robust block; 0 disables them.
        They also need an explicit random source: set model.bootstrap_rng to an
        int seed, a numpy generator, or Parameters.generator.  There is no
        implicit fallback to the process-wide np.random stream.

    Assumption: "varnames must match the number and order of columns in X
    """

    # ===================
    # CLASS FUNCTIONS
    # ===================
    """
    1. void __init__(self);
    2. void setup(self, X, y, ...);
    3. void fit(self);
    4. p <-- compute_probabilities(self, betas, X, avail);
    5. Hinv <-- compute_hessian_inverse(self, grad);
    6. result <-- bfgs_optimization(self, betas, X, y, weights, avail, maxiter); 
    7. result <-- scipy_bfgs_optimization(self, betas, X, y, weights, avail, maxiter, ftol, gtol, jac);
    8. loglik <-- get_loglik_null(self); 
    9. loglik <-- validation_loglik(self, validation_X, validation_Y, avail=None, weights=None, betas=None);
    10. (loglik, grad) <-- get_loglik_and_gradient(self, betas, X, y, weights, avail);
    """

    ''' --------------------------------- '''
    ''' Function. Constructor             '''
    ''' --------------------------------- '''
    def __init__(self, _jax = None): # {
        super(MultinomialLogit, self).__init__(_jax)  # Base class initialisations
        self.descr = "MNL"
        self._pure_mnl_information_criteria = type(self) is MultinomialLogit
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def compute_hessian_inverse_dummy(self, grad):
        return None

    def compute_hessian_inverse(self, grad):
    # {
        H = np.dot(grad.T, grad)  # Outer product of per-observation scores
        if not np.all(np.isfinite(H)) or np.linalg.matrix_rank(H) < H.shape[0]:
            return None
        try:
            Hinv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None

        ''' QUERY. IS THIS NECESSARY? WHY NOT CHOOSE ONE APPROACH? '''
        '''try:
            Hinv = np.linalg.inv(H)  # O(n^3) operation
        except Exception:  # use pseudo inverse if normal inverse fails
            Hinv = np.linalg.pinv(H)  # O(n^3) operation'''

        return Hinv
    # }

    '''21/08/2025: new boxcox tranfromation so that we can apply it to nested Logit - '''
    def apply_combined_transformation(self, X, lambdas):
        """
        Apply transformations to all variables in X.
        Fixed variables remain unchanged, while transformed variables
        undergo the Box-Cox transformation.
        """
        # Preallocate transformed matrix
        X_transformed = np.zeros_like(X)

        # Determine which variables to transform
        fixed_idx = ~self.fxtransidx  # Indices of fixed variables
        trans_idx = self.fxtransidx  # Indices of transformed variables

        # Fixed variables: No transformation
        X_transformed[:, :, fixed_idx] = X[:, :, fixed_idx]

        # Transformed variables: Apply Box-Cox transformation
        with np.errstate(divide='ignore', invalid='ignore'):  # Suppress warnings for log(0)
            X_transformed[:, :, trans_idx] = np.where(
                lambdas == 0,
                np.log(X[:, :, trans_idx] + 1e-6),  # Log transform for lambda = 0
                ((X[:, :, trans_idx] ** lambdas) - 1) / lambdas  # Box-Cox for lambda != 0
            )

        return X_transformed


    ''' -------------------------------------------------------------------- '''
    ''' Function.                                                            '''
    ''' -------------------------------------------------------------------- '''
    def setup(self, X, y, varnames=None, alts=None, isvars=None, transvars=None,
        transformation="boxcox", ids=None, weights=None, avail=None,
        base_alt=None, fit_intercept=False, init_coeff=None, maxiter=2000,
        ftol=1e-6, gtol=1e-6, return_grad=True, return_hess=True,
        method="slsqp", scipy_optimisation=True, l2_penalty=0.5, l1_penalty=0.1,
        dtype=None):
    # {

        self.l2_penalty = float(l2_penalty)
        self.l1_penalty  = float(l1_penalty)
        self.reassign_penalty(self.l2_penalty * 0.5)
        self.fit_intercept = fit_intercept
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # RECAST AS NUMPY NDARRAY
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        X, y, varnames, alts, isvars, transvars, ids, weights, panels, avail = \
            self.set_asarray(X, y, varnames, alts, isvars, transvars, ids, weights, None, avail)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # CHECK FOR MISTAKES IN DATA
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        self.validate_inputs(X, y, alts, varnames)
        # REMOVED: , isvars, ids, weights, None, base_alt, fit_intercept, maxiter)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # RECORD PARAMETERS AS MEMBER VARIABLES
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        self.X, self.y = X, y
        # Opt-in storage dtype (e.g. dtype=np.float32) to halve the design
        # footprint during search-phase fits. Default None = keep caller dtype
        # (historically float64). Does not change numerics unless requested.
        if dtype is not None:
            self.X = np.asarray(self.X, dtype=dtype)
            self.y = np.asarray(self.y, dtype=dtype)
            if weights is not None:
                weights = np.asarray(weights, dtype=dtype)
            if avail is not None:
                avail = np.asarray(avail, dtype=dtype)

        if self.X.shape[1] > 0 and self.X[0].dtype == np.object_:
            Xis_numeric = pd.to_numeric(self.X.flatten(), errors='coerce').reshape(self.X.shape)
            Xis_numeric = np.nan_to_num(Xis_numeric, nan=0)
            self.X = Xis_numeric

        self.pre_process(alts, varnames, isvars, transvars, base_alt, fit_intercept, transformation, maxiter, panels)
        self.weights, self.avail = weights, avail
        self.init_coeff = init_coeff
        self.ftol, self.gtol  = ftol, gtol
        self.return_grad, self.return_hess = return_grad, return_hess
        self.method = method
        # Parameter bounds handed to scipy's L-BFGS-B (None = unbounded).
        # Subclasses (e.g. nested logit) may override this.
        self.bounds = None
        self.scipy_optimisation = scipy_optimisation

        HessianFunction = Callable[[np.ndarray], np.ndarray]
        # ``return_hess=False`` is the opt-out: use the dummy (returns None).
        # The old ordering selected the dummy when the caller *asked* for a
        # Hessian, so every SLSQP fit reported all-zero standard errors and
        # tripped the singularity penalty in post_process.
        self.function_hessian: HessianFunction = self.compute_hessian_inverse \
            if return_hess else self.compute_hessian_inverse_dummy

        Args = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, float, bool]
        OptimizeFunction = Callable[[Args], OptimizeResult]
        self.optimizer: OptimizeFunction = self.scipy_bfgs_optimization \
            if scipy_optimisation else self.bfgs_optimization

        self.panels = panels
        self.jac = True if self.return_grad else False
        self.fxidx, self.fxtransidx = [], []  # Initialise empty arrays
        # FIX ME
        for var in self.asvars: # {
            is_transvar = var in self.transvars     # True or False state
            self.fxidx.append(not is_transvar)
            self.fxtransidx.append(is_transvar)
        # }

        if self.transformation == "boxcox": # {
            self.trans_func = boxcox_transformation
            self.transform_deriv = boxcox_param_deriv
        # }

        self.fixedtransvars = self.transvars
        self.X, self.Xnames = self.setup_design_matrix(self.X)

        #expected_length = self.Kf + self.Kftrans * 2 #remove 
        expected_length_betas = self.Kf + self.Kftrans # Add 
        expected_length_lambdas = self.Kftrans # Add 
 
        expected_length = expected_length_betas + expected_length_lambdas #Add 
        if self.init_coeff is None:
            #self.betas = np.repeat(0.1, expected_length)# Remove 
            self.betas = np.append((np.repeat(0.00, expected_length_betas)), np.repeat(0, expected_length_lambdas))# Add
        else: #{
            self.betas = self.init_coeff

        # }

        if self.weights is not None:
            self.weights = self.weights.reshape(self.X.shape[0], self.X.shape[1]) # Match the size of X

        if self.avail is not None:
            self.avail = self.avail.reshape(self.X.shape[0], self.X.shape[1]) # Match the size of X

        # The code self.y.reshape(-1, self.J) is reshaping the array self.y into a two-dimensional
        # array with a specified number of columns (self.J) while inferring the appropriate number
        # of rows based on the size of the original array.



        self.y = self.y.reshape(-1, self.J)
        if self.avail is not None:
            if (not np.all(np.isin(self.avail, [0, 1]))
                    or np.any(np.sum(self.avail, axis=1) == 0)
                    or np.any((self.y > 0) & (self.avail == 0))):
                raise ValueError("Availability must be binary, with a nonempty choice set and chosen alternatives available")


        self.obs_prob = np.mean(self.y, axis=0)  # Compute: obs_prob[j] = average(y[:,j])



    # }

    def wide_setup(self, X_wide, y_chosen, varnames, n_alts,
                   ids=None, empirical_init=False, base_alt=0, **setup_kw):
        """
        Setup accepting wide-format data (one row per case, features shared
        across alternatives) instead of the standard long format.

        Parameters
        ----------
        X_wide : ndarray (N, F)
            Feature matrix - one row per case.  All features are treated as
            alternative-INVARIANT (isvars).
        y_chosen : ndarray (N,) int
            Chosen alternative index per case in [0, n_alts-1].
        varnames : list[str]
            Feature names matching X_wide columns.
        n_alts : int
            Number of alternatives (K).
        ids : ndarray (N,) int, optional
            Case identifiers.  Defaults to np.arange(N).
        empirical_init : bool
            If True, initialise betas from empirical log-shares rather than
            zeros - better warm-start for imbalanced alternatives.
        **setup_kw
            Forwarded to self.setup().
        """
        N = len(y_chosen)
        K = int(n_alts)
        if ids is None:
            ids = np.arange(N, dtype=np.int32)
        else:
            ids = np.asarray(ids, dtype=np.int32)

        # Preallocate the long-format arrays once instead of building K
        # per-alternative chunks and vstacking them (which transiently holds
        # ~2x the final memory). Layout matches the old code: alt-major blocks,
        # then the same lexsort by (ids, alt) below.
        _nF = X_wide.shape[1]
        X_long = np.empty((N * K, _nF), dtype=float)
        y_long = np.empty(N * K, dtype=float)
        ids_long = np.empty(N * K, dtype=np.int32)
        _y_is_alt = (np.asarray(y_chosen).reshape(-1) == np.arange(K)[:, None])
        for alt in range(K):
            _sl = slice(alt * N, (alt + 1) * N)
            X_long[_sl] = X_wide
            y_long[_sl] = _y_is_alt[alt].astype(float)
            ids_long[_sl] = ids
        _alt_col = np.repeat(np.arange(K, dtype=np.int32), N)

        sort_idx = np.lexsort((_alt_col, ids_long))
        X_long = X_long[sort_idx]
        y_long = y_long[sort_idx]
        ids_sorted = ids_long[sort_idx]
        alts = np.arange(K, dtype=np.int32)
        full_varnames = list(varnames)

        if empirical_init and 'init_coeff' not in setup_kw:
            counts = np.bincount(y_chosen.astype(int), minlength=K).astype(float)
            counts = np.maximum(counts, 1.0)
            log_shares = np.log(counts / counts.sum())
            init_intercepts = log_shares[1:] - log_shares[0]
            init = np.zeros((K - 1) * len(full_varnames))
            for k in range(K - 1):
                init[k * len(full_varnames)] = init_intercepts[k]
            setup_kw['init_coeff'] = init

        setup_kw.pop('empirical_init', None)

        self.setup(
            X=X_long, y=y_long,
            varnames=full_varnames,
            alts=alts,
            isvars=full_varnames,
            ids=ids_sorted,
            base_alt=base_alt,
            **setup_kw,
        )
        return self


    def predict_setup(self, X_new, varnames, est_coeff, avail_new=None, isvars = None, ids = None, transvars = None, alts =None, y = None, J = None, base_alt=None, fit_intercept=True):
        """
        Predict choice probabilities and compute logsums for new data using the fitted model.

        Parameters:
        ----------
        X_new : numpy.ndarray
            New input data for prediction. Shape: (n_observations, n_alternatives, n_variables).
        avail_new : numpy.ndarray, optional
            Availability indicators for alternatives. Shape: (n_observations, n_alternatives).
            If None, assumes all alternatives are available.

        Returns:
        -------
        Tuple[np.ndarray, np.ndarray]
            - Predicted choice probabilities for each alternative (shape: [n_observations, n_alternatives]).
            - Logsums (shape: [n_observations]) representing the expected utility of the choice set.
        """
        transformation = 'boxcox'
        if not hasattr(self, 'coeff_est'):
            raise ValueError("Model must be trained before predicting.")
        # Snapshot fitted state: pre_process() below resets attributes, but
        # prediction must not destroy the model the user just fitted.
        _fitted_state = {name: getattr(self, name, None)
                         for name in ('coeff_est', 'coeff_names', 'stderr', 'zvalues',
                                      'pvalues', 'loglik', 'aic', 'bic')}
        if y is None:
            y = X_new.iloc[:, 0] ## dummy
        if ids is None:
            raise ValueError('need ids')
        if varnames is None:
            raise ValueError('need varnames')
        if fit_intercept:
            self.fit_intercept = True
        X_new, y, varnames, alts, isvars, transvars, ids, weights, panels, avail_new = \
            self.set_asarray(X_new, y, varnames, alts, isvars, transvars, ids, None, None, avail_new)

        self.pre_process(alts, varnames, isvars, transvars, base_alt, fit_intercept, transformation, panels = panels)

        # Restore fitted state wiped by pre_process (prediction must be side-effect free).
        for name, val in _fitted_state.items():
            setattr(self, name, val)

        # Start from clean index arrays: after fit() these hold numpy bool arrays,
        # and re-appending to them would either crash or corrupt the masks.
        self.fxidx, self.fxtransidx = [], []
        for var in self.asvars:  # {
            is_transvar = var in self.transvars  # True or False state
            self.fxidx.append(not is_transvar)
            self.fxtransidx.append(is_transvar)
            # }

        if self.transformation == "boxcox":  # {
            self.trans_func = boxcox_transformation
            self.transform_deriv = boxcox_param_deriv
            # }

        self.fixedtransvars = self.transvars
        self.X_new, self.Xnames = self.setup_design_matrix(X_new)
        X_new = self.X_new
        # Ensure X_new is 3D (N x J x K) and availability matrix is 2D (N x J)
        if len(X_new.shape) != 3:
            if J is not None:

                self.J = J
                print(f'new {J} alternative')
            X_new = X_new.reshape((self.N, self.J, self.Kf))
            print(f"X_new must be 3D (N x J x K), got shape {X_new.shape}. Reshaping..")

        # Update dimensions (N, J) for prediction
        self.N, self.J, _ = X_new.shape

        # Accept availability in short format (N, J) or long format
        # ((N*J,) flags, one per observation-alternative row); normalise to
        # the (N, J) matrix expected by compute_probabilities.
        if avail_new is not None:
            if avail_new.ndim == 1 and avail_new.size == self.N * self.J \
                    and avail_new.shape[0] != self.N:
                avail_new = avail_new.reshape(self.N, self.J)
            elif avail_new.ndim == 2 and avail_new.shape[0] != self.N \
                    and avail_new.shape[0] == self.N * self.J:
                col0 = avail_new[:, 0]
                if avail_new.shape[1] > 1 and not np.allclose(col0[:, None], avail_new):
                    raise ValueError(
                        f"avail_new must have shape ({self.N}, {self.J}) "
                        f"or ({self.N * self.J},); got {avail_new.shape}")
                avail_new = np.asarray(col0).reshape(self.N, self.J)

        # Set default availability if none provided
        if avail_new is None:
            avail_new = np.ones((self.N, self.J))

        # Use fitted coefficients and compute probabilities/logsums
        betas = est_coeff
        choice_probabilities, logsums = self.compute_probabilities(betas, X_new, avail_new, return_logsum=True)
        #logsums is in (N, J, K) format, how to

        return choice_probabilities, logsums







    ''' -------------------------------------------------------------------- '''
    ''' Function. Fit multinomial and/or conditional logit models            '''
    ''' -------------------------------------------------------------------- '''
    def fit(self, **kwargs):
    # {
        self.Hinv = None
        #this is grabbing the wrong X, I am going to try and supply this as an argument, it will only do this if kwargs is degined
        args = (kwargs.get('betas',self.betas), kwargs.get('X',self.X), self.y, self.weights, self.avail,
                self.maxiter, self.ftol, self.gtol, self.jac)
        result = self.optimizer(*args)  # Unpack the tuple and apply the optimizer
        fit_X = args[1]
        self._accept_stationary_point(result, fit_X)
        if self._pure_mnl_information_criteria:
            if self.return_hess and 'covariance_status' not in result:
                self.get_loglik_and_gradient(result['x'], fit_X, self.y, self.weights, self.avail)
                result['hess_inv'] = self.Hinv
                result['covariance_status'] = 'opg' if self.Hinv is not None else 'failed'
                result['covariance_message'] = 'Score outer product is singular or non-finite' if self.Hinv is None else ''
            self.Hinv = result.get('hess_inv') if self.return_hess else None
            result['hess_inv'] = self.Hinv
            self.covariance_status = result.get('covariance_status', 'failed' if self.return_hess else 'not_requested')
            self.covariance_message = result.get('covariance_message', '')
            if self.covariance_status == 'failed':
                logging.warning("MNL covariance estimation failed: %s", self.covariance_message)
            utility = self._mnl_utility(result['x'], fit_X)
            masked = np.where(self.avail > 0, utility, -np.inf) if self.avail is not None else utility
            logp = np.sum(self.y * utility, axis=1) - logsumexp(masked, axis=1)
            if self.weights is not None:
                logp = logp * self.weights[:, 0]
            result['fun'] = -float(np.sum(logp))

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Save predicted and observed probabilities to display in summary
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        #todo just overide latent class fit there
        if 'is_latent_class' not in result.keys(): # i.e., result['is_latent_class'] is not defined
        # {
            p = self.compute_probabilities(result['x'], fit_X, self.avail)
            self.ind_pred_prob = p
            self.choice_pred_prob = p
            self.pred_prob = np.mean(p, axis=0) # Compute: pred_prob[j] = average(p[:,j])
        # }

        sample_size = self.X.shape[0]   # Code shortcut for next line
        #print('better name')
        if 'is_latent_class' in result.keys():
            if self.is_latent_class is not None:
                post_names = [self.latent_class_names, self.member_params_spec]
            else:
               
               post_names = [self.Xnames, self.member_params_spec]
            self.post_process(result, post_names, sample_size)

        else: # i.e., result['is_latent_class'] is defined
            self.post_process(result, self.Xnames, sample_size)
    # }


    def _accept_stationary_point(self, result, X=None):
        """Record a failed fit as successful when the point is stationary.

        SLSQP reports ``success=False`` whenever its line search or iteration
        budget gives up first, which also happens at a point it can no longer
        improve.  ``post_process`` turns that into ``converged=False``, and a
        specification search then discards a better-fitting model as invalid.
        ``get_loglik_and_gradient`` records the achieved gradient in
        ``gtol_res``, so a negligible gradient separates this from a fit that
        genuinely stopped short of a solution.

        Only gradient-based fits are re-checked: without a gradient there is
        nothing to test, and computing one would silently change the problem
        the caller asked to solve.
        """
        if result.get('success', False) or not self.return_grad:
            return
        # One extra evaluation at the returned point; it also refreshes
        # ``Hinv``/``gtol_res`` there, which is where post_process reads them.
        self.get_loglik_and_gradient(
            result['x'], self.X if X is None else X, self.y, self.weights, self.avail)
        grad_norm = float(self.gtol_res)
        n_cases = max(int(getattr(self, 'N', 1) or 1), 1)
        absolute = grad_norm <= max(float(self.gtol), _STATIONARITY_TOL)
        per_case = (grad_norm / n_cases) <= _STATIONARITY_TOL_PER_CASE
        if np.isfinite(grad_norm) and (absolute or per_case):
            result['success'] = True

    def _mnl_utility(self, betas, X):
        Xf = X[:, :, self.fxidx]
        X_trans = X[:, :, self.fxtransidx]
        XB = 0
        if self.Kf > 0:
            B = betas[0:self.Kf]
            XB = Xf.dot(B)
        Xtrans_lmda = None
        if sum(self.fxtransidx):
            B_transvars = betas[self.Kf:(self.Kf+self.Kftrans)]
            lambdas = betas[(self.Kf + self.Kftrans):].copy()
            # applying transformations
            Xtrans_lmda = self.trans_func(X_trans, lambdas)
            XB_trans = Xtrans_lmda.dot(B_transvars)
            XB += XB_trans

        return XB.reshape(self.N, self.J)

    def compute_probabilities(self, betas, X, avail, return_logsum = False):
        """Compute choice probabilities for each alternative."""
        XB = self._mnl_utility(betas, X)
        max_XB = np.max(np.where(avail > 0, XB, -np.inf) if avail is not None else XB, axis=1, keepdims=True)
        max_XB = np.where(np.isfinite(max_XB), max_XB, 0)
        XB = XB - max_XB  # Subtract max value from each row
        eXB = np.exp(np.where(avail > 0, XB, -np.inf) if avail is not None else XB)
        if avail is not None:
            eXB = eXB*avail

        div = np.sum(eXB, axis=1, keepdims=True)
        # Guard against rows where every alternative is unavailable (sum = 0)
        p = eXB / div if np.all(div) else np.divide(eXB, div, out=np.zeros_like(eXB), where=div != 0)
        if return_logsum:
            logsums = np.log(np.sum(eXB, axis=1)) + max_XB.flatten()
            #logsums = np.log(np.sum(eXB, axis=1))
            return p, logsums
        return p


    ''' ------------------------------------------------------------ '''
    ''' Function. Compute choice probabilities for each alternative  '''
    ''' ------------------------------------------------------------ '''
    def _compute_probabilities(self, betas, X, avail):
    # {
        Xf = X[:, :, self.fxidx]  # Extract a particular matrix
        XB = np.zeros(Xf.shape[0])  # Initialize XB with zeros and the correct shape
        if self.Kf > 0:
            B = betas[:self.Kf]  # Extract first Kf elements of betas
            XB = Xf.dot(B)  # Perform matrix multiplication

        # NOTE: self.fxtransidx is a boolean array
        # and code "sum(self.fxtransidx)" is a proxy for "list(self.fxtransidx).count(True)"

        if any(self.fxtransidx): # {
            KTot = self.Kf + self.Kftrans # Compute the cardinality - scalar
            B_transvars = betas[self.Kf:KTot] # Extract elements [Kf:KTot]
            lambdas = betas[KTot:] # Extract elements [KTot+1:]
            X_trans = X[:, :, self.fxtransidx] # Extract a particular matrix
            XB += self.trans_func(X_trans, lambdas).dot(B_transvars) # Apply transformation and multiply by B_transvars
        # }

        XB = truncate(XB, -max_exp_val, max_exp_val) # Truncate if bound exceeded
        XB = XB.reshape(self.N, self.J)  # Reshape as a matrix - WHY?ALREADY A MATRIX?
        eXB = np.exp(XB)  # Evaluate exponential values!

        if avail is not None:
            eXB *= avail   # i.e., Use in-place multiplication operator. Equivalent to: eXB = eXB * avail

        div = np.sum(eXB, axis=1, keepdims=True)    # Compute the sum along
        p = eXB / div if np.all(div) else np.zeros_like(eXB) # Scale matrix values. Avoid division by zero

        return p  # matrix with dimension ? x ?
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Compute log-likelihood, gradient, and hessian    '''
    ''' ---------------------------------------------------------- '''
    def get_loglik_and_gradient(self, betas, X, y, weights, avail):
    # {
        self.total_fun_eval += 1
        p = self.compute_probabilities(betas, X, avail)

        # ~~~~~~~~~~~~~~~~~~~~~~~
        # Compute Log likelihood
        # ~~~~~~~~~~~~~~~~~~~~~~~
        lik = np.sum(y * p, axis=1)     # Sum the elements across axis = 1
        lik = truncate_lower(lik, min_val)    # Remove zero values, i.e., lik[lik == 0] = min_val
        loglik = np.log(lik)            # Log each element
        if weights is not None:
            loglik = loglik * weights[:, 0]  # doesn't matter which column
        loglik = np.sum(loglik)         # Sum up the elements
        if not self.return_grad:
            if self.l2_penalty > 0:
                loglik = loglik - 0.5 * self.l2_penalty * np.dot(betas, betas)
            loglik = loglik - self.regularize_l1_loglik(betas)
            return (-loglik, )
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Individual contribution to the gradient
        # and position of trans vars -  B_trans, lambdas, X_trans
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        Kmax = self.Kf + self.Kftrans
        ymp = y - p

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Compute grad
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if self.return_grad:
            grad = np.einsum('nj,njk -> nk', ymp, X[:, :, self.fxidx]) if self.Kf > 0 else np.zeros((ymp.shape[0], 0))

            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # Compute individual contribution of trans to the gradient
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            if self.Kftrans > 0: # {
                X_trans = X[:, :, self.fxtransidx]  # Use expanded design-matrix indices (aligned with X)
                lambdas = betas[Kmax:]  # Extract elements [Kmax+1:]
                Xtrans_lmda = self.trans_func(X_trans, lambdas)
                gtrans = np.einsum('nj,njk -> nk', ymp, Xtrans_lmda)
                der_Xtrans_lmda = self.transform_deriv(X_trans, lambdas)
                B_trans = betas[self.Kf:Kmax]  # Extract elements [Kf:Kmax]
                der_XBtrans = np.einsum('njk,k -> njk', der_Xtrans_lmda, B_trans)
                gtrans_lmda = np.einsum('nj,njk -> nk', ymp, der_XBtrans)
                grad = np.concatenate((grad, gtrans, gtrans_lmda), axis=1) if grad.size \
                    else np.concatenate((gtrans, gtrans_lmda), axis=1)  # (N, K)
            # }

            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # Assuming grad.shape = (m, n) and weights.shape = (m, k)
            if weights is not None:
                # Compute grad = np.transpose(np.transpose(grad) * weights[:, 0])
                # The code below takes the first column of the weights array and reshapes it into a column vector.
                # The reshape converts weights_first_column into a 2d array with a single column.
                weights_first_column = weights[:, 0] # Select first column for element-wise multiplication
                grad *= weights_first_column.reshape(-1, 1) # Element-wise multiplication using broadcasting
                # The "*=" operation multiplies each column of grad with weights_first_column
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            self.Hinv = self.function_hessian(grad)  # Conditionally compute Hinv based upon return_hess flag
            grad = np.sum(grad, axis=0)     # Compute grad_[i] = sum(j, grad[i][j])
            if self.l2_penalty > 0 and self.return_grad:
                grad = grad - self.l2_penalty * betas
            grad = grad - self.regularize_l1_grad(betas)
            self.gtol_res = np.linalg.norm(grad, ord=np.inf)  # Compute the norm of "grad"

        penalty = self.regularize_loglik(betas)
        loglik = loglik - penalty
        loglik = loglik - self.regularize_l1_loglik(betas)
        
        result = (-loglik, -grad, self.Hinv) if self.return_grad and self.return_hess \
            else (-loglik, -grad) if self.return_grad else (-loglik,)
        return result
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Compute the log-likelihood on the validation set '''
    ''' using the betas fitted using the training set              '''
    ''' ---------------------------------------------------------- '''
    def get_validation_loglik(self, validation_X, validation_Y, avail=None, weights=None, betas=None):
    # {
        validation_X, Xnames = self.setup_design_matrix(validation_X)
        validation_Y = validation_Y.reshape(self.N, self.J)
        betas = betas if betas is not None else self.coeff_est
        res = self.get_loglik_and_gradient(betas, validation_X, validation_Y, avail=avail, weights=weights)
        loglik = res[0]
        return loglik
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''
    def scipy_bfgs_optimization(self, betas, X, y, weights, avail, maxiter, ftol, gtol, jac, return_opg=False, sklearn=None):
    # {
        

        
        args = (X, y, weights, avail)

        def _objective(beta):
            """Scipy objective: (f, g) only.

            ``get_loglik_and_gradient`` may also return the cached Hessian
            inverse as a third element; SciPy's ``jac=True`` contract is a
            two-tuple, and some SciPy versions reject the extra item.
            """
            out = self.get_loglik_and_gradient(beta, X, y, weights, avail)
            return (out[0], out[1]) if jac else out[0]

        # SLSQP does not accept ``gtol``; passing it only raised an
        # OptimizeWarning and left the achieved gradient unchecked (see the
        # stationarity test in ``fit``).  Only the gradient methods that read
        # it get it, so other scipy methods stay warning-free too.
        options = {'maxiter': maxiter, 'disp': False}
        if str(self.method).lower() in ('bfgs', 'l-bfgs-b'):
            options['gtol'] = gtol
        if self.method == 'L-BFGS-B':
            result = minimize(_objective, betas,
                              jac=jac, method=self.method, bounds=self.bounds, tol=ftol, options=options)



        else:
            if not self._jax:
                with timer("Minimization"):
                    self.return_grad = True
                    jac = True
                    self.robust = False
                    result = minimize(_objective, betas,
                                 jac=jac,
                                 method=self.method, tol=ftol, options=options)

            else:
                with timer("Minimization"):
                    result = self.optimize(betas, X, y, weights, avail)
                    #print(result.fun)
                    self.robust = False
                #result = jax.scipy.optimize.minimize(self.get_loglik_and_gradient, betas, args=args, method = 'BFGS')
                #print(result.fun)

            '''
            result = minimize(self.compute_log_lik, betas,
                              args=args, jac=self.compute_gradient_opg, hess=self.compute_hessian_opg, method=self.method, tol=ftol, options=options)
            '''

            #betas_s = result.x



            if self.robust:

                # 1 Get gradient per observation and OPG (meat)
                loglik, grad, opg = self.get_loglik_and_gradient(result.x, X, y, weights, avail, return_opg=True)



                bread= result.hess_inv + np.eye(result.hess_inv.shape[0]) * 1e-6
                # Bread: inverse of negative Hessian
                #bread = np.linalg.inv(H_loglik)

                # 32 Sandwich formula: robust variance-covariance
                robust_varcov = bread @ opg @ bread
                #robust_varcov = bread@ self.gradients_per_obs@bread
                # 4️ Robust standard errors
                robust_se = np.sqrt(np.diag(robust_varcov))
                alt = np.sqrt(np.diag(np.linalg.pinv(opg)))
                self.robust_se = robust_se

                # 5️ Optional: robust correlation matrix
                self.robust_corr = robust_varcov / np.outer(robust_se, robust_se)

                # Bootstrap SEs refit the model num_bootstrap times: opt-in only
                # via model.bootstrap_reps (default 0 = off) to avoid unbounded
                # time/memory inside search-phase fits.
                _n_boot = int(getattr(self, 'bootstrap_reps', 0) or 0)
                if _n_boot > 0:
                    self.bootstrap_se = self._calculate_bootstrap_se(
                        num_bootstrap=_n_boot,
                        X=X,
                        y=y,
                        weights=weights,
                        avail=avail,
                        betas=betas
                    )
                else:
                    self.bootstrap_se = None



        return result
    # }


    def _bootstrap_random_source(self):
        """Random source for bootstrap resampling; never the global stream.

        Set ``model.bootstrap_rng`` to an int seed, a numpy generator (such as
        ``np.random.default_rng(...)``), or the run's ``Parameters.generator``.
        """
        source = getattr(self, "bootstrap_rng", None)
        if source is None:
            raise ValueError(
                "bootstrap standard errors need an explicit random source; set "
                "model.bootstrap_rng to an int seed, a numpy generator, or "
                "Parameters.generator before fitting."
            )
        if isinstance(source, (int, np.integer)) and not isinstance(source, bool):
            return np.random.default_rng(int(source))
        return source

    def _calculate_bootstrap_se(self, num_bootstrap, X, y, weights, avail, betas):
        """
        Calculate bootstrap standard errors for a 3D input X.

        Parameters:
        - num_bootstrap: Number of bootstrap replicates.
        - X: A 3D array (n, p, k), where:
            - n: Number of observations.
            - p: Number of predictors.
            - k: Additional dimension (e.g., time steps, channels).
        - y: Outcome data (1D array).
        - weights: Optional weights for the observations.
        - avail: Optional availability mask for the observations.
        - betas: Initial parameter estimates.

        Returns:
        - bootstrap_se: Bootstrap standard errors for the parameters (shape: (p, k)).
        """
        # Get dimensions of X
        n, p, k = X.shape  # n: observations, p: predictors, k: additional dimension

        # Store bootstrap parameter estimates for each replicate
        bootstrap_params = np.zeros((num_bootstrap, len(betas)))
        rng = self._bootstrap_random_source()

        for i in range(num_bootstrap):
            # 1️⃣ Resample indices with replacement
            bootstrap_indices = rng.choice(n, size=n, replace=True)
            X_bootstrap = X[bootstrap_indices, :, :]  # Resample along the first dimension
            y_bootstrap = y[bootstrap_indices]
            weights_bootstrap = weights[bootstrap_indices] if weights is not None else None
            avail_bootstrap = avail[bootstrap_indices] if avail is not None else None

            # 2️⃣ Refit the model for the bootstrap sample
            result = minimize(
                self.get_loglik_and_gradient,
                betas,
                args=(X_bootstrap, y_bootstrap, weights_bootstrap, avail_bootstrap),
                jac=True,
                method=self.method,
                tol=1e-6,
                options={'maxiter': 1000}
            )

            # 3️⃣ Store the parameter estimates for this bootstrap replicate
            bootstrap_params[i, :] = result.x

        # 4️⃣ Calculate the standard errors as the standard deviation of the parameter estimates
        bootstrap_se = np.std(bootstrap_params, axis=0)  # Shape: (p, k)

        return bootstrap_se




    ''' ---------------------------------------------------------- '''
    ''' Function. This code is an implementation of the            '''
    ''' Broyden–Fletcher–Goldfarb–Shanno (BFGS) algorithm update   '''
    ''' rule for the inverse Hessian matrix (Hinv).                 '''
    ''' ---------------------------------------------------------- '''
    def bfgs_optimization(self, betas, X, y, weights, avail, maxiter, ftol, gtol, jac):
    # {
        res, g, *hessian = self.get_loglik_and_gradient(betas, X, y, weights, avail)
        Hinv = hessian[0] if hessian else None
        if Hinv is None:
            Hinv = np.eye(len(betas))
        current_iteration = 0
        resnew, gnew, s = 0, 0, 0

        while True:
        # {
            old_g = g
            Hinv_g = -Hinv.dot(g)

            #  This code is a loop that implements backtracking line search:
            #  each trial step is re-evaluated FROM THE SAME base point with a
            #  halved step size until the objective stops improving.
            step = 2
            beta0 = betas.copy()  # Base point: rejected trial steps must not accumulate
            max_iterations = 1000  # Define a maximum number of iterations to prevent infinite loops
            for _ in range(max_iterations): # {
                step /= 2       # i.e. step = step / 2
                s = step * Hinv_g
                betas = beta0 + s
                resnew, gnew = self.get_loglik_and_gradient(betas, X, y, weights, avail)[:2]
                if resnew <= res or step < 1e-10: break
            else:
                print("Maximum iterations reached without convergence.")
            # }

            old_res = res
            res = resnew
            g = gnew

            # Compute intermediate terms
            delta_g = g - old_g
            s_dot_delta_g = s.dot(delta_g)
            delta_g_Hinv = delta_g[None, :].dot(Hinv)
            s_outer_s = np.outer(s, s)

            # Compute the first term
            first_term_numerator = s_dot_delta_g + delta_g_Hinv.dot(delta_g)
            first_term = (first_term_numerator * s_outer_s) / (s_dot_delta_g ** 2)

            # Compute the second term
            Hinv_dot_delta_g = Hinv.dot(delta_g)
            second_term = (np.outer(Hinv_dot_delta_g, s) + np.outer(s, delta_g_Hinv)) / s_dot_delta_g

            # Update Hinv
            Hinv += first_term - second_term

            # Evaluate termination conditions
            current_iteration = current_iteration + 1  # Increment counter
            converged = (abs(res - old_res) < 0.00001)
            limit_reached = (current_iteration > maxiter)
            if (converged or limit_reached): break

        # }

        result  = {'success': converged, 'x': betas, 'fun': res, 'hess_inv': Hinv, 'nit': current_iteration}
        return result
    # }

    # ----------------------------------------------------------------
    # JAX-based MLE optimisation
    # ----------------------------------------------------------------
    @staticmethod
    def _jax_mnl_negloglik(betas, X_jax, y_jax, avail_jax, fxidx, fxtransidx, Kf, Kftrans, weights_jax=None):
        """Pure-JAX negative log-likelihood for the MNL/conditional logit model.

        Parameters
        ----------
        betas      : jax array  (Kf + Kftrans + Kftrans,)  [fixed | beta_trans | lambdas]
        X_jax      : jax array  (N, J, K)
        y_jax      : jax array  (N, J)   one-hot
        avail_jax  : jax array  (N, J) or None
        fxidx      : bool array (K,) – fixed variable mask
        fxtransidx : bool array (K,) – transformed variable mask
        Kf         : int – number of fixed variables
        Kftrans    : int – number of transformed variables
        """
        import jax.numpy as jnp

        # Fixed-coefficient utility contribution
        XB = jnp.zeros((X_jax.shape[0], X_jax.shape[1]))
        if Kf > 0:
            Xf = X_jax[:, :, fxidx]          # (N, J, Kf)
            B  = betas[:Kf]
            XB = jnp.einsum('njk,k->nj', Xf, B)

        # Box-Cox transformed utility contribution
        if Kftrans > 0:
            Xt      = X_jax[:, :, fxtransidx]          # (N, J, Kftrans)
            B_t     = betas[Kf:Kf + Kftrans]
            lambdas = jnp.clip(betas[Kf + Kftrans:], -5, 5)  # (Kftrans,)
            Xt_safe = jnp.clip(Xt, min_val, None)
            log_Xt = jnp.log(Xt_safe)
            safe_lambda = jnp.where(jnp.abs(lambdas) < 1e-7, 1.0, lambdas)
            Xt_bc   = jnp.where(
                jnp.abs(lambdas) < 1e-7,
                log_Xt + lambdas * log_Xt**2 / 2 + lambdas**2 * log_Xt**3 / 6,
                jnp.expm1(safe_lambda * log_Xt) / safe_lambda
            )
            XB = XB + jnp.einsum('njk,k->nj', Xt_bc, B_t)

        # Numerical stability: subtract row-max before softmax
        from jax.scipy.special import logsumexp
        masked = jnp.where(avail_jax > 0, XB, -jnp.inf) if avail_jax is not None else XB
        log_denom = logsumexp(masked, axis=1)
        loglik = jnp.sum(y_jax * XB, axis=1) - log_denom
        if weights_jax is not None:
            loglik = loglik * weights_jax[:, 0]
        return -jnp.sum(loglik)

    # ------------------------------------------------------------------
    # Per-shape JIT cache: avoids recompilation when the same (n_rows,
    # Kf, Kftrans) combination is visited again during GA search.
    #
    # MEMORY: bounded LRU; compiled callables do not capture model instances
    # or their data arrays.
    # ------------------------------------------------------------------
    _JIT_CACHE_MAXSIZE = max(
        0, int(os.environ.get("SEARCHLIBRIUM_MNL_JIT_CACHE_MAXSIZE", "4"))
    )
    _jit_cache: "OrderedDict[tuple, tuple]" = OrderedDict()

    @classmethod
    def _jit_cache_get(cls, key):
        """Fetch a live cache entry, dropping it if its owner was collected."""
        entry = cls._jit_cache.get(key)
        if entry is None:
            return None
        ref, value = entry
        if ref is not None and ref() is None:
            cls._jit_cache.pop(key, None)
            return None
        cls._jit_cache.move_to_end(key)
        return value

    @classmethod
    def _jit_cache_put(cls, key, value, owner):
        """Insert an entry, evicting least-recently-used ones past maxsize."""
        try:
            ref = weakref.ref(owner)
        except TypeError:
            ref = None
        cls._jit_cache[key] = (ref, value)
        cls._jit_cache.move_to_end(key)
        while len(cls._jit_cache) > cls._JIT_CACHE_MAXSIZE:
            cls._jit_cache.popitem(last=False)

    @classmethod
    def _clear_jit_cache(cls):
        """Drop all cached JIT-compiled functions to free XLA memory."""
        import gc
        cls._jit_cache.clear()
        try:
            import jax
            jax.clear_caches()
        except Exception:
            pass
        gc.collect()

    def optimize(self, betas, X, y, weights=None, avail=None):
        """JAX-accelerated optimisation using value_and_grad and scipy.

        The exact Hessian of the negative log-likelihood is evaluated at the
        optimum with ``jax.hessian`` (autodiff) and attached to the returned
        result as ``result['hess_inv']``, so ``post_process`` derives standard
        errors from the exact inverse-Hessian rather than the quasi-Newton
        (BFGS) approximation.

        If the observed information cannot be inverted, a central finite
        difference of the likelihood gradient is attempted. Singular or
        non-positive information is reported as a covariance failure.
        L1/L2 penalties affect fitting but are excluded from the covariance.
        """
        try:
            import jax
            import jax.numpy as jnp
            from scipy.optimize import minimize as sp_min

            jax.config.update("jax_enable_x64", True)
            X_jax     = jnp.array(X,    dtype=jnp.float64)
            y_jax     = jnp.array(y,    dtype=jnp.float64)
            avail_jax = jnp.array(avail, dtype=jnp.float64) if avail is not None else None
            weights_jax = jnp.array(weights, dtype=jnp.float64) if weights is not None else None

            fxidx       = jnp.array(self.fxidx,      dtype=bool)
            fxtransidx  = jnp.array(self.fxtransidx, dtype=bool)
            Kf, Kftrans = int(self.Kf), int(self.Kftrans)
            def _fn(b, _X, _y, _av, _weights):
                return MultinomialLogit._jax_mnl_negloglik(
                    b, _X, _y, _av, fxidx, fxtransidx, Kf, Kftrans, _weights)

            # ── per-shape JIT cache ────────────────────────────────
            # The data is passed as explicit arguments so JAX traces once per
            # shape and accepts any concrete array of matching shape at call
            # time.
            _cache_key = (X.shape, tuple(self.fxidx), tuple(self.fxtransidx), Kf, Kftrans)
            _compiled = self._jit_cache_get(_cache_key)
            if _compiled is None:
                _compiled = jax.jit(jax.value_and_grad(_fn))
                self._jit_cache_put(_cache_key, _compiled, None)
            # ────────────────────────────────────────────────────────

            def _obj(betas_np):
                b     = jnp.array(betas_np, dtype=jnp.float64)
                v, g  = _compiled(b, X_jax, y_jax, avail_jax, weights_jax)
                l1_pen  = self.l1_penalty * np.sum(np.abs(betas_np))
                l1_grad = self.l1_penalty * np.sign(betas_np)
                l2_pen = 0.5 * self.l2_penalty * np.dot(betas_np, betas_np)
                return (float(v) + l1_pen + l2_pen,
                        np.array(g, dtype=np.float64) + l1_grad + self.l2_penalty * betas_np)

            options = {'maxiter': self.maxiter, 'disp': False}
            if str(self.method).lower() == 'bfgs':
                options['gtol'] = self.gtol
            result = sp_min(
                _obj, betas, jac=True, method=self.method, tol=self.ftol,
                options=options)

            result['hess_inv'] = None
            result['covariance_status'] = 'not_requested'
            if not self.return_hess:
                return result

            def invert_information(H):
                H = (H + H.T) / 2.0
                if not np.all(np.isfinite(H)):
                    raise ValueError("non-finite information matrix")
                diagonal = np.diag(H)
                if np.any(diagonal <= 0):
                    raise ValueError("non-positive information diagonal")
                scale = np.sqrt(diagonal)
                scaled = H / np.outer(scale, scale)
                eig = np.linalg.eigvalsh(scaled)
                if eig[0] <= max(eig[-1] * 1e-10, 0.0):
                    raise ValueError("singular or non-positive information matrix")
                return np.linalg.inv(scaled) / np.outer(scale, scale)

            args = (X_jax, y_jax, avail_jax, weights_jax)
            try:
                H = np.asarray(jax.hessian(_fn)(jnp.asarray(result.x), *args), dtype=float)
                result['hess_inv'] = invert_information(H)
                result['covariance_status'] = 'observed'
            except Exception as exc:
                try:
                    columns = []
                    for i in range(len(result.x)):
                        step = 1e-4 * max(1.0, abs(result.x[i]))
                        delta = np.zeros_like(result.x)
                        delta[i] = step
                        gp = np.asarray(_compiled(jnp.asarray(result.x + delta), *args)[1])
                        gm = np.asarray(_compiled(jnp.asarray(result.x - delta), *args)[1])
                        columns.append((gp - gm) / (2 * step))
                    result['hess_inv'] = invert_information(np.column_stack(columns))
                    result['covariance_status'] = 'finite_difference'
                    result['covariance_message'] = f"Autodiff information failed: {exc}"
                except Exception as fallback_exc:
                    result['covariance_status'] = 'failed'
                    result['covariance_message'] = f"Autodiff: {exc}; finite difference: {fallback_exc}"
            return result

        except Exception as e:
            print(f"[JAX optimizer] falling back to scipy: {e}")
            self._jax = False
            try:
                return self.scipy_bfgs_optimization(
                    betas, X, y, weights, avail,
                    self.maxiter, self.ftol, self.gtol, True, False)
            finally:
                self._jax = True
# }