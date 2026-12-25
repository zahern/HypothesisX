"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
IMPLEMENTATION: ORDERED LOGIT
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
try:
    import misc
except ImportError:
    from . import misc

try:
    from ._maturity import warn_if_experimental
except ImportError:  # loose-script import
    from _maturity import warn_if_experimental

'''
THEORY: Ordered Logit models the cumulative probabilities of being in a 
particular category or higher (or lower) based on thresholds. It assumes
 an underlying continuous latent variable that determines the category.

Ordered Logit assumes the Proportional Odds assumption, which means the 
effect of the independent variables is assumed to be the same for each 
threshold (i.e., across all categories).

NOTATION: 
N - number of observations (a.k.a., samples)
J - number of categories (a.k.a., alternatives)
K - number of features (a.k.a., predictor variables)
Y - observed category (a.k.a., ordinal variable); |Y| = N
Y* - unobserved dependent (latent) variable (continuous); |Y*| = Nx1
j - category index; j = 1,...,J
X - Explanatory variables; |X| = N x K
thr - thresholds between categories; |thr| = J-1
err - error term; follows logistic distribution; |err| = N
params - vector of parameters to be estimated; |params| = (K + 1)  + (J - 1)
param = [beta[0], beta[1],...,beta[K], thr[1], thr[2],..., thr[J-1]]

Assumption: Y is a function of Y*
Y[i] = 1 if Y*[i] <= thr[1]
Y[i] = 2 if thr[1] < Y*[i] <= thr[2]
Y[i] = 3 if thr[2] < Y*[i] <= thr[3]
...
Y[i] = J if Y*[i] > thr[J-1] 

Note: Y* is not measured
Assumption: Y* = X.beta + err
Y*[i] = sum(j=1,..,J: X[i,j].beta[j] + err[i]
 
Let Z[i] = sum(j=1,..,J: X[i,j].beta[j] = E(Y*[i])

P(Y=j|X) = P(thr[j-1] < Y* <= thr[j])
         = cdf(thr[j] - X.beta) - cdf(thr[j-1] - X.beta)

?:
cdf(p) = ln(p/(1-p))  
cdf(p) = 1 / (1 + e^-p) 
cdf(p) = e^p / (1 + e^p)

GOAL: Identify optimal thr and betas 

'''

''' ---------------------------------------------------------- '''
''' LIBRARIES                                                  '''
''' ---------------------------------------------------------- '''
import numpy as np
try:
    from _choice_model import DiscreteChoiceModel, resolve_jax_backend
    from Halton import Draws
    from MixedLogit import*
except ImportError:
    from ._choice_model import DiscreteChoiceModel, resolve_jax_backend
    from .Halton import Draws
    from .MixedLogit import *    
from scipy import stats
from scipy.optimize import minimize

import inspect
import os
from collections import OrderedDict

minval = 1E-30












# Extract first n elements of the array
# Note: This function provides a "in-place" reference
def get_first_elements(arr: np.ndarray, n)->np.ndarray:
    return arr[:n]

# Extract last n elements of the array
# Note: This function provides an "in-place" reference
def get_last_elements(arr: np.ndarray, n)->np.ndarray:
    return arr[-n:]

# Ordered thresholds from an increment block, i.e. [tau_1 level, J-2 gaps]
# The first entry is the level of tau_1 and stays free (it may be negative);
# the later entries are gaps and are clipped at zero, so the thresholds come
# out ordered. OrderedLogit spends its last J - 1 parameters this way, and the
# ordinal measurement branch of hybrid_choice reuses this one implementation.
def thresholds_from_increments(delta: np.ndarray, xp=np, transform: bool = True) -> np.ndarray:
    delta = xp.asarray(delta, dtype=float)
    if not transform:
        return xp.cumsum(delta)
    gaps = xp.concatenate((delta[:1], xp.maximum(delta[1:], 0.0)))
    return xp.cumsum(gaps)

# Replace last n elements of the array
def set_last_elements(arr: np.ndarray, n, sub_arr: np.ndarray):
    arr[-n:] = sub_arr

def set_first_elements(arr: np.ndarray, n, sub_array: np.ndarray):
    arr[:n] = sub_array

''' ---------------------------------------------------------- '''
''' Function. Perform Cholesky decomposition on the Hessian 
Assumes H is positive-definite.                                '''
''' ---------------------------------------------------------- '''
def cholesky_decomposition(H):
# {
    try:
        L = np.linalg.cholesky(H)
        return L
    except np.linalg.LinAlgError:
        print("Matrix is not positive-definite")
        return None
# }

def compute_inverse_cholesky(H):
# {
    L = cholesky_decomposition(H)
    if L is not None:
        # L is the lower triangular matrix, so we need to solve for L^-1
        L_inv = np.linalg.inv(L)  # Inverse of lower triangular matrix L

        # H^-1 = (L^-1)^T @ L^-1
        H_inv = np.dot(L_inv.T, L_inv)  # (L^-1)^T * L^-1
        return H_inv
    else:
        return None
# }

try:
    from multinomial_logit import MultinomialLogit
    from MixedLogit import MixedLogit
except ImportError as e:
    from .multinomial_logit import MultinomialLogit
    from .MixedLogit import MixedLogit



''' ---------------------------------------------------------- '''
''' CLASS FOR ESTIMATION OF ORDERED LOGIT                      '''
''' ASSUMPTION: ALL DATA SHOULD BE NORMALISED                  '''
''' ---------------------------------------------------------- '''
class OrderedLogit():
# {
    __status__ = "BETA"
    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''
    def __init__(self, _jax=None, **kwargs):
    # {
        self.descr = "ORL"
        self.delta_transform = kwargs.get('dt',True)
        # None follows the global default engine (numba -> numpy, no JAX).
        self._jax, self.np = resolve_jax_backend(_jax)
        self.setup(**kwargs)
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''
    def normalize_data(self):
    # {
        self.normalize = True
        self.min_data = self.X.min(axis=0)
        self.max_data = self.X.max(axis=0)
        self.range_of_data = self.max_data - self.min_data
        self.X = (self.X - self.min_data) / self.range_of_data
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''
    def standardize_data(self):
    # {
        self.X_mean = self.X.mean(axis=0)
        self.X_std_dev = self.X.std(axis=0)
        self.X = (self.X - self.X_mean) / self.X_std_dev
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. names = (1/2, 2/3, ... J-1/J)                    '''
    ''' ---------------------------------------------------------- '''
    def define_labels(self):
    # {
        self.labels = ["constant"] if self.fit_intercept else []
        self.labels += [self.varnames[i] for i in range(0, self.K)]
        self.labels += ['threshold: ' + str(i) + '/' + str(i+1) for i in range(1, self.J)]
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Set up the model                                 '''
    ''' ---------------------------------------------------------- '''
    def setup(self, varnames = None, **kwargs):
    # {
        # Assumption - X & y must be dataframes
        self.X = kwargs.get('X')  # The full dataframe
        if varnames is not None:
            self.varnames = varnames
        else:
            self.varnames = self.X.columns.tolist()
        self.X = np.asarray(self.X)  # The explanatory variables only
        self.y = kwargs.get('y')  # The full dataframe
        self.y = np.asarray(self.y)  # The observed ordinal values only

        self.N = self.X.shape[0]    # Number of observations (samples)
        self.K = self.X.shape[1]    # Number of predictor variables
        self.J = kwargs.get('J')    # Number of ordinal categories => categories = {0, 1, ..., J-1}


        self.fit_intercept = kwargs.get('fit_intercept', False)
        self.nparams = self.K + self.J -1 +int(self.fit_intercept)  # i.e., intercept + self.K + self.J - 1

        self.params = kwargs.get('start')
        if self.params is None:
            self.params = np.zeros(self.nparams, dtype=float)

        # Outputs
        self.y_latent = np.zeros(self.N, dtype=float)
        self.stderr = np.zeros(self.nparams)
        self.signif_lb = np.zeros(self.nparams)
        self.signif_ub = np.zeros(self.nparams)
        self.pvalues = np.zeros(self.nparams)
        self.zvalues = np.zeros(self.nparams)

        # Undefined:
        self.loglik = None
        self.aic = None
        self.bic = None
        self.method = None

        self.normalize = kwargs.get('normalize')
        if self.normalize: self.normalize_data()

        distr = kwargs.get('distr', 'probit')
        if distr == 'probit':
            self.distr = stats.norm
        elif distr == 'logit':
            self.distr = stats.logistic
        else:
            self.distr = distr

        self.fit_intercept = kwargs.get('fit_intercept', False)   # Add intercept
        self.define_labels()
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Extract thresholds -> last self.J - 1 elements   '''
    ''' ---------------------------------------------------------- '''
    def get_thresholds(self, params: np.ndarray)->np.ndarray:
    # {
        delta = get_last_elements(params, self.J - 1)
        return thresholds_from_increments(delta, self.np, self.delta_transform)
    # }

    def set_thresholds(self, values: np.ndarray):
        set_last_elements(self.params, self.J - 1, values)

    ''' ---------------------------------------------------------- '''
    ''' Function. Extract betas from the params array              '''
    ''' ---------------------------------------------------------- '''
    def get_beta(self, params: np.ndarray)->np.ndarray:

        return get_first_elements(params, int(self.fit_intercept)+ self.K) # Return params[0],...,params[self.K]

    def set_beta(self, beta:np.ndarray):
        set_first_elements(self.params, int(self.fit_intercept) + self.K, beta)

    def reported_params(self)->np.ndarray:
        """Point estimates aligned to ``labels``: ``[beta | thresholds]``.

        The optimiser works in ``[beta | delta]`` increments
        (``thresholds = cumsum(delta)``), so ``self.params`` must never be
        paired directly with threshold labels / standard errors.
        """
        beta = np.asarray(self.get_beta(self.params), dtype=float).ravel()
        thr = np.asarray(self.get_thresholds(self.params), dtype=float).ravel()
        return np.concatenate([beta, thr])

    ''' ---------------------------------------------------------- '''
    ''' Function. Linear prediction of latent variable             '''
    ''' i.e., beta[0] + compute X.beta + offset '''
    ''' |X| = N x K and |beta| = K                                 '''
    ''' ---------------------------------------------------------- '''
    def compute_latent(self, X: np.ndarray, beta: np.ndarray)-> np.ndarray:
    # {
        #y_latent = X.dot(beta[1:])  # Compute dot product, i.e., X.beta
        if(self.fit_intercept):
            # params layout is [intercept, K slopes, ...]: broadcast the
            # intercept across cases (a bare beta[0] scalar here silently
            # dropped every slope and broke all downstream shapes).
            y_latent = beta[0] + X.dot(beta[1:1 + self.K])
        else:
            y_latent=X.dot(beta)
        return y_latent
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function: Find which category is associated with each value'''
    ''' category[n] = j if values[n] <= thresholds[j+1] and        '''
    ''' values[n] > thresholds[j] for n in [0..N-1]                '''
    ''' ---------------------------------------------------------- '''
    def find_category(self, values: np.ndarray, thresholds: np.ndarray)->np.ndarray:
    # {
        category = np.digitize(values, thresholds)
        return category
    # Note: Subtract - 1 to convert indexing starting from 1 to indexing starting from 0
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Compute ordinal outcome. Y= F(Y*, thresholds)    '''
    ''' ---------------------------------------------------------- '''
    def predict_category(self, y_latent: np.ndarray, thresholds: np.ndarray)->np.ndarray:
         return self.find_category(y_latent, thresholds)

    ''' ---------------------------------------------------------- '''
    ''' Function. Predicted probabilities for each categorical level
    i.e., Compute P(Y=j|X) = P(thr[j-1] < Y* <= thr[j])  for all j   
    Note: Given Y* = X.beta, then: P(Y=j|X) = cdf(thr[j] - X.beta) - cdf(thr[j-1] - X.beta)    
    Note: Define cut = [-inf, thr[1], thr[2], ... thr[J-1], inf] 
    Hence, |cut| = self.J + 1           
    Compute: prob[n][j] = self.prob_interval(cut[j] - y_latent[n], cut[j+1] - y_latent[n])
    for n, j in np.ndindex(self.N, self.J)
    '''
    ''' ---------------------------------------------------------- '''
    def compute_probability(self, X: np.ndarray, params: np.ndarray)-> np.ndarray:
    # {
        thresholds = self.get_thresholds(params)
        beta = self.get_beta(params)
        self.y_latent = self.compute_latent(X, beta)   # y_latent = X.beta; |y_latent| = N x 1

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Vectorized approach, using broadcasting
        # Note: [:-1] => Ignore last element
        # Note: [1:]  => Ignore first element
        # Note: |cut[:-1]| = |cut[1:]| = self.J and |low| = |high| = self.N x self.J
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # jax.numpy.concatenate (self.np when _jax=True) requires actual
        # ndarrays, unlike regular numpy which auto-converts bare lists.
        cut = self.np.concatenate((self.np.array([-self.np.inf]), thresholds, self.np.array([self.np.inf])))
        y_latent = self.y_latent[:, None]  # Add a second dimension => |y_latent| = (self.N, 1)
        low = cut[:-1] - y_latent  # Compute: cut[j] - y_latent[n] for j in range(0, self.J - 1)
        high = cut[1:] - y_latent  # Compute: cut[j + 1] - y_latent[n] for j in range(1, self.J - 1)
        prob = self.prob_interval(low, high) # Note: |prob| = self.N x self.J
        return prob
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. CDF and PDF calculations                         '''
    ''' ---------------------------------------------------------- '''
    def cdf(self, value: np.ndarray)-> np.ndarray:
        return self.distr.cdf(value)

    def pdf(self, value: np.ndarray)-> np.ndarray:
        return self.distr.pdf(value)

    ''' ---------------------------------------------------------- '''
    ''' Function. Interval probability                             '''
    ''' Probability that a value falls within interval (low, up]   '''
    ''' ---------------------------------------------------------- '''
    def prob_interval(self, low: np.ndarray, high: np.ndarray)-> np.ndarray:
        p = self.cdf(high) - self.cdf(low)
        
        
        return p

    ''' ---------------------------------------------------------- '''
    ''' Function. This function calculates how likely it is to observe 
    the actual ordinal category for each individual data point, given
    the model parameters (including coefficients and thresholds).
    The likelihood is a product of probabilities across observations, hence we
    take the log of each probability to form the log-likelihood.
    Note: p[n][j] = P(Y[n] = j)
    
    like(Y[n] |X, beta, thresholds) = P(Y[n] = y_obs[n])
    '''
    def get_loglike_obs(self, params: np.ndarray)->np.ndarray:
    # {
        p = self.compute_probability(self.X, params) # |p| = N x J
        p = self.np.clip(p, minval, 1.0)  # Elements: Force value to range (0, 1]
        like = self.np.array([p[n][self.y[n]] for n in range(self.N)])
        return self.np.log(like)
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def get_loglike(self, params: np.ndarray)->float:
        loglike_obs = self.get_loglike_obs(params)  # Log-likelihood for each observation
        loglik = self.np.sum(loglike_obs)
        return loglik

    ''' ---------------------------------------------------------- '''
    ''' Function. Change the predictors and hence K, X, names      '''
    ''' ---------------------------------------------------------- '''
    def revise_specification(self, K, X, names):
    # {
        self.K = K
        self.X = X
        self.varnames = list(names)
        self.nparams = self.K + self.J - 1 + int(self.fit_intercept)
        self.define_labels()
        self.params = self.np.zeros(self.nparams)
        self.stderr = self.np.zeros(self.nparams)
        self.signif_lb = self.np.zeros(self.nparams)
        self.signif_ub = self.np.zeros(self.nparams)
        self.pvalues = self.np.zeros(self.nparams)
        self.zvalues = self.np.zeros(self.nparams)
    # }




    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    # Objective is to maximize the score
    # minimize = True => Transform maximization to equivalent minimization objective
    def evaluate(self, params: np.ndarray, minimize=True)->float:
    # {
        self.loglik = self.get_loglike(params)
        score = self.loglik
        return -score if minimize else score
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def get_loglike_gradient(self, params: np.ndarray, delta: np.ndarray):
    # {
        score = self.evaluate(params)
        gradient = self.compute_gradient_central(params, delta)
        return (score, gradient)
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def compute_gradient(self, params:np.ndarray, delta:np.ndarray)->np.ndarray:
    # {
        gradient = np.zeros_like(params)  # create an array
        f = self.evaluate(params)
        for i in range(len(params)):
        # {
            orig = params[i]
            params[i] = orig + delta[i] # perturb value
            f_plus = self.evaluate(params)
            params[i] = orig # restore value
            gradient[i] = (f_plus - f) / (delta[i])
        # }
        return gradient
    # }

    def compute_gradient_central(self, params:np.ndarray, delta:np.ndarray)->np.ndarray:
    # {
        gradient = np.zeros_like(params) # create an array
        for i in range(len(params)):
        # {
            orig = params[i]
            params[i] = orig + delta[i]
            case_1 = self.evaluate(params)
            params[i] = orig - delta[i]
            case_2 = self.evaluate(params)
            params[i] = orig # restore value
            gradient[i] = (case_1 - case_2) / (2.0 * delta[i])
        # }
        return gradient
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def get_hessian(self, eps=1e-6):
    # {
        N = self.nparams  # Cardinality of hessian matrix
        # This manual finite-difference scheme mutates `params`/`hessian`
        # in-place throughout (params[i] = ..., hessian[i, :] = ...), which
        # jax arrays (self.np.zeros/self.np.copy when _jax=True) don't
        # support -- it isn't JAX-traced anyway, so use plain, mutable numpy
        # regardless of self._jax.
        hessian = np.zeros((N, N))  # Initialise hessian matrix
        delta = [eps] * N
        params = np.array(self.params)
        df_0 = self.compute_gradient_central(params, delta)
        for i in range(N):  # i.e., for i = 0, 1, ..., N-1
        # {
            params[i] += eps  # Increment by epsilon
            df_1 = self.compute_gradient_central(params, delta)
            hessian[i, :] = (df_1 - df_0) / eps  # Compute the gradient for row i elements
            params[i] -= eps  # Undo the change
        # }
        return hessian

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def get_hessian_2(self, eps=1e-6):
        N = self.nparams  # Cardinality of hessian matrix
        hessian = self.np.zeros((N, N))  # Initialise hessian matrix

        for i in range(N):
            for j in range(i, N):
                params = self.np.copy(self.params)  # Create a copy of the parameters
                # Perturb the parameters in all four combinations
                params[i] += eps
                params[j] += eps
                case_1 = self.evaluate(params)
                params[j] -= 2.0 * eps
                case_2 = self.evaluate(params)
                params[i] -= 2.0 * eps
                case_4 = self.evaluate(params)
                params[j] += 2.0 * eps
                case_3 = self.evaluate(params)
                # Compute the second-order mixed partial derivative for hessian[i, j]
                hessian[i, j] = (case_1 - case_2 - case_3 + case_4) / (4.0 * eps ** 2.0)
                hessian[j, i] = hessian[i, j]
        return hessian
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def get_hessian_central(self, eps=1e-6):
    # {
        N = self.nparams  # Cardinality of Hessian matrix
        hessian = np.zeros((N, N))  # Initialize Hessian matrix
        params = np.copy(self.params)
        delta = [eps] * N

        for i in range(N):  # Iterate over parameters to compute second derivatives
            # Perturb parameter i positively and negatively by eps
            params[i] += eps
            df_pos = self.compute_gradient_central(params, delta)

            params[i] -= 2.0 * eps  # Perturb parameter i negatively by 2*eps
            df_neg = self.compute_gradient_central(params, delta)

            # Compute second derivative using central difference
            hessian[i, :] = (df_pos - df_neg) / (2.0 * eps)

            # Reset parameter i to original value
            params[i] += eps

        return hessian
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def get_bic(self, loglike):
        return np.log(self.N) * self.nparams - 2.0 * loglike

    def get_aic(self, loglike):
         return 2.0 * self.nparams - 2.0 * loglike

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    ''' Compute the standard errors - a measure of the variability 
        or uncertainty of a sample statistic. It describes how much the sample statistic 
        is expected to vary from the true population parameter. In other words, the 
        standard error provides an indication of the precision of an estimate.  
        SMALLER => BETTER ESTIMATE    
    '''
    def compute_stderr(self, tol):
    # {
    # Working covariance is for the optimiser space [beta | delta]. The
    # reported quantities are [beta | thresholds] with thresholds =
    # cumsum(delta), so the threshold block needs the delta method:
    # Cov(t) = C Cov(delta) C' with C lower-triangular ones. Previously the
    # raw delta SEs were printed next to threshold estimates (and paired
    # with them in z/p/CIs), which is why threshold rows showed CIs that
    # did not even contain the estimate.
    # self.stderr is stored REPORT-aligned (beta SEs + threshold SEs) so it
    # matches labels/zvalues/pvalues/CIs; self.varcov stays in working
    # space, with the reported-space counterpart in self.varcov_reported.
        hessian = self.get_hessian(tol)
        inverse = self.np.linalg.pinv(hessian) # Conventional approach
        # Keep the full covariance for path/mediation analysis (delta-method
        # SEs of indirect effects need off-diagonal terms, not just stderr).
        try:
            self.varcov = np.asarray(inverse, dtype=float)
        except Exception:
            self.varcov = None
        rep = self.reported_params()
        n_beta = int(np.asarray(self.get_beta(self.params), dtype=float).size)
        n_thr = int(self.J - 1)
        if (self.varcov is not None and self.varcov.shape == (self.nparams, self.nparams)
                and n_beta + n_thr == self.nparams and np.all(np.isfinite(self.varcov))):
            _C = np.tril(np.ones((n_thr, n_thr)))
            _J = np.zeros((self.nparams, self.nparams))
            _J[:n_beta, :n_beta] = np.eye(n_beta)
            _J[n_beta:, n_beta:] = _C
            _Vrep = _J @ self.varcov @ _J.T
            _Vrep = (_Vrep + _Vrep.T) / 2.0
            self.varcov_reported = _Vrep
            diag = np.clip(np.diag(_Vrep), minval, None)
        else:  # exotic layout (e.g. mixed variants): fall back to working SEs
            self.varcov_reported = None
            try:
                diag = np.clip(np.diag(np.asarray(inverse, dtype=float)), minval, None)
            except Exception:
                diag = np.full(self.nparams, np.nan)
        # Standard errors are the square root of the diagonal elements of the variance-covariance matrix
        self.stderr = np.sqrt(diag)
        self.stderr_thr = np.asarray(self.stderr[n_beta:], dtype=float)
        # Increments pinned at the optimiser lower bound make the
        # finite-difference Hessian (through the cumsum/clip kink)
        # unreliable — flag it instead of reporting a bogus ~0 SE.
        try:
            _delta_raw = np.asarray(self.params, dtype=float).ravel()[n_beta:]
            if _delta_raw.size and bool(np.any(_delta_raw[1:] <= 1e-12)):
                import warnings as _warnings
                _warnings.warn(
                    "OrderedLogit: a threshold increment sits at its lower "
                    "bound; threshold standard errors are unreliable "
                    "(boundary solution).")
        except Exception:
            pass
    # }

    def cov_params(self, robust=False):
        """Parameter covariance matrix aligned to ``labels``.

        Mirrors ``DiscreteChoiceModel.cov_params`` (see _choice_model.py) so
        mediation/path analysis can use off-diagonal terms.  Ordered logit
        has no sandwich variant, so ``robust`` is accepted and ignored.
        """
        import pandas as _pd
        _est = np.asarray(getattr(self, 'params', []), dtype=float).ravel()
        _p = int(_est.size)
        if _p == 0:
            raise ValueError("cov_params: model has no estimated parameters "
                             "(was fit() called?)")
        _V = getattr(self, 'varcov_reported', None)
        if _V is None:
            # No delta-method covariance (exotic layout): fall back to the
            # working-space matrix so the call still succeeds.
            _V = getattr(self, 'varcov', None)
        if _V is None:
            raise ValueError("cov_params: no covariance available "
                             "(missing varcov — refit so compute_stderr runs)")
        try:
            _V = np.asarray(_V, dtype=float)
        except Exception as _e:
            raise ValueError(f"cov_params: stored covariance not array-like "
                             f"({_e!r})")
        if _V.shape != (_p, _p) or not np.all(np.isfinite(_V)):
            raise ValueError(f"cov_params: stored covariance has shape "
                             f"{tuple(_V.shape)}, expected ({_p}, {_p}) with "
                             f"finite entries")
        _names = list(getattr(self, 'labels', []) or [])
        if len(_names) != _p:
            _names = [str(_n) for _n in _names[:_p]]
            _names += [f"param_{i}" for i in range(len(_names), _p)]
        _V = (_V + _V.T) / 2.0
        return _pd.DataFrame(_V, index=_names, columns=_names)

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    ''' Compute a 95% confidence interval for each coefficient. 
        Identify the range within which the true coefficient is likely to 
        lie with a given confidence level..
    '''
    def compute_confidence_intervals(self):
        rep = self.reported_params()
        se = np.asarray(self.stderr, dtype=float)
        # Align lengths defensively (exotic layouts fall back to working SEs).
        _n = min(int(rep.size), int(se.size))
        self.signif_lb = rep[:_n] - 1.96 * se[:_n] # i.e. signif_lb[i] = params[i] - 1.96 * stderr[i]
        self.signif_ub = rep[:_n] + 1.96 * se[:_n] # i.e.,signif_ub[i] = params[i] + 1.96 * stderr[i]

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    ''' The z-value is used to test the null hypothesis that the coefficient is equal
        to zero (i.e., there is no effect).
        It represents the number of standard deviations a particular data point is away from the mean of a distribution
        BELOW 1.96 => NOT STATISTICALLY SIGNIFICANT 
    '''
    def compute_zvalues(self):
    # {
    # z-values pair REPORTED estimates (beta | thresholds) with their SEs.
    # Using raw optimiser deltas here previously produced threshold z-rows
    # that belonged to the increments, not the thresholds.
        rep = np.asarray(self.reported_params(), dtype=float)
        se = np.asarray(self.stderr, dtype=float)
        _n = min(int(rep.size), int(se.size), int(self.nparams))
        z = np.full(_n, np.nan)
        for i in range(_n):
        # {
            if se[i] > minval:
                z[i] = rep[i] / se[i]
        # }
        self.zvalues = np.clip(z, -np.inf, np.inf)  # Set limits
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    ''' NULL HYPOTHESIS: NO EFFECT OR NO DIFFERENCE, I.E, COEFFICIENT IS ZERO'''
    ''' < 0.05 => REJECT NULL HYPOTHESIS. IT DOES HAVE A SIGNIFICANT EFFECT '''
    ''' > 0.05 => FAIL TO REJECT NULL HYPOTHESIS. IT IS UNLIKELY TO HAVE A SIGNIFICANT EFFECT'''
    def compute_pvalues(self):
    # {
        if self.nparams < 100:
            self.pvalues = 2.0 * (1.0 - stats.t.cdf(np.abs(self.zvalues), df=self.nparams))
        else:
            self.pvalues = 2.0 * (1.0 - stats.norm.cdf(np.abs(self.zvalues)))
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def post_process(self):
    # {
        self.loglik = self.evaluate(self.params, False)
        self.aic = self.get_aic(self.loglik)
        self.bic = self.get_bic(self.loglik)
        self.compute_stderr(1E-4) # The tolerance can be temperamental. USe 1E-2
        self.compute_zvalues()
        self.compute_pvalues()
        self.compute_confidence_intervals()

        if self.normalize:
            self.unscale_param()
            print("Beta(unscaled) =",self.unscaled_beta)
            print("Threshold(unscaled) =",self.unscaled_threshold)
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def unscale_param(self):
    # {
        self.unscaled_beta = self.unscale_beta()
        self.unscaled_threshold  = self.unscale_threshold()
    # }

    def unscale_beta(self):
    # {
        beta = (self.get_beta(self.params)).copy()
        off = int(self.fit_intercept)
        for k in range(0, self.K):
            beta[k+off] = beta[k+off] / self.range_of_data[k]
        return beta
    # }

    def unscale_threshold(self):
    # {
        beta = (self.get_beta(self.params)).copy()
        threshold = self.get_thresholds(self.params).copy()
        off = int(self.fit_intercept)
        offset = sum(beta[k+off] * self.min_data[k] / self.range_of_data[k] for k in range(self.K))
        threshold += offset  # i.e., threshold[j] += sum for j in range(self.J):
        return threshold
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. '''
    ''' ---------------------------------------------------------- '''
    def report(self):
    # {
        print("=" * 110)
        print("Method: ",self.method)
        print("Log-Likelihood: {:.5f}".format(self.loglik))
        print("AIC: {:.5f}".format(self.aic))
        print("BIC: {:.5f}".format(self.bic))
        print("=" * 110)

        # Print out table:
        print("{:>20} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}"
        .format("Coeff","Estimate","Std.Err.","z-val","p-val","[0.025","0.975]"))
        print("-" * 110)
        cond = "{:>20} {:>12.6f} {:>12.6f} {:>12.6f} {:>12.6f} {:>12.6f} {:>12.6f}"
        lb = 0

        thr = self.get_thresholds(self.params)
        beta = self.get_beta(self.params)
        params = self.reported_params()
        se = np.asarray(self.stderr, dtype=float)
        zv = np.asarray(self.zvalues, dtype=float)
        pv = np.asarray(self.pvalues, dtype=float)
        ci_lb = np.asarray(self.signif_lb, dtype=float)
        ci_ub = np.asarray(self.signif_ub, dtype=float)
        _n = min(int(self.nparams), int(params.size), int(se.size),
                 int(zv.size), int(pv.size), int(ci_lb.size), int(ci_ub.size),
                 len(self.labels))

        for i in range(lb, _n):
        # {
            formatted_str = cond.format(self.labels[i], params[i], se[i],
                zv[i], pv[i], ci_lb[i], ci_ub[i])
            if pv[i] < 0.05:
                formatted_str += (" (*)")
            print(formatted_str)
        # }
        print("=" * 110)
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Fit the model                                    '''
    ''' ---------------------------------------------------------- '''
    def fit(self, method='L-BFGS-B', start=None):
    # {
        options = {'maxiter': 50000}
        tol = 1e-8 # tol = 1e-5
        self.method = method

        if start is None:
            start = [0] * self.nparams
            value = [1] * (self.J - 2) # These are the deltas
            set_last_elements(start, self.J - 2, value)

        delta = self.np.ones(self.nparams) * tol
        bounds_beta = [(-self.np.inf, self.np.inf)] * (self.K + 1+int(self.fit_intercept))  # K+1 betas + 1 threshold. [-inf, inf]
        bounds_delta = [(minval, self.np.inf)] * (self.J - 2)  # These are deltas. [0, inf]
        # bounds_beta/bounds_delta are plain Python lists of tuples; jax.numpy
        # (self.np when _jax=True) requires actual ndarrays for concatenate,
        # unlike regular numpy which auto-converts -- convert explicitly.
        bounds = self.np.concatenate((self.np.array(bounds_beta), self.np.array(bounds_delta)))
        args = (delta,)  # Make sure this is a tuple by adding a comma
        optimize_result = minimize(fun=self.get_loglike_gradient, x0=start, args=args,
            method='L-BFGS-B', tol=tol, jac=True, options=options, bounds=bounds)

        self.params = optimize_result.x  # Extract results
        self.post_process()
    # }
# }


class OrderedLogitLong(OrderedLogit):
    ''' ---------------------------------------------------------- '''
    ''' Initialization                                             '''
    ''' ---------------------------------------------------------- '''

    def __init__(self, **kwargs):
        # NOTE: intentionally NOT calling OrderedLogit.__init__ (which would
        # invoke self.setup(**kwargs) via its own body, before this class's
        # own setup() override runs again below). But `super(OrderedLogit,
        # self).__init__()` skips OrderedLogit entirely in the MRO and calls
        # object.__init__() instead, so self._jax/self.np (normally set in
        # OrderedLogit.__init__) were never initialized -- replicate that
        # minimal setup here directly.
        _jax = kwargs.get('_jax', None)
        # None follows the global default engine (numba -> numpy, no JAX).
        self._jax, self.np = resolve_jax_backend(_jax)
        self.delta_transform = True
        self.setup(**kwargs)

    #setup_function
    #get the fitted params
    def get_init_params(self):
        return self.params

    def setup(self, **kwargs):
        """
        Initialize the OrderedLogitLong class with IDs for long-format data.

        Args:
            X (array-like): Predictor variable in long format (1D or 2D array).
            y (array-like): Response variable in long format (1D array, ordinal).
            ids (array-like): ID or group identifier for each observation (1D array).
            J (int): Number of ordinal categories.
            distr (str): Distribution ('logit' or 'probit').
            start (array-like, optional): Initial parameter values. Default is zeros.
            normalize (bool): Whether to normalize the predictors. Default is False.
            fit_intercept (bool): Whether to include an intercept in the model. Default is True.
        """
        '''Sunset this TODO get panels
        if kwargs.get('panels'):
            if self.panels is not None:
                # panels size
                J = kwargs.get('J')

                self.P_i = ((np.unique(self.panels, return_counts=True)[1]) / J).astype(int)
                self.P = np.max(self.P_i)
                self.N = len(self.P_i)
        '''

        # Convert X, y, and ids to NumPy arrays
        varnames = kwargs.get('varnames', None)
        if varnames is not None:
            self.varnames = varnames
        else:
            raise Exception('must pass in varnames')
        self.X = self.np.asarray(kwargs.get('X')) # Ensure X is 2D
        #i want X to be panels

        self.y = self.np.asarray(kwargs.get('y'))

        self.ids = self.np.asarray(kwargs.get('ids'))
        self.obs = self.np.unique(self.ids)

        # Dimensions
        self.N_obs = self.X.shape[0]  # Total number of observations
        self.N = len(self.np.unique(self.ids))  # Number of unique panels
        self.fit_intercept = bool(kwargs.get('fit_intercept', False))
        raw_K = self.X.shape[1]  # Number of predictors in the design matrix
        self.J = kwargs.get('J')  # Number of ordinal categories
        try:
            self.X = kwargs.get('X').reshape(self.N, self.J, raw_K)
        except:
            # true division produces a float, which .reshape() rejects
            self.X = kwargs.get('X').reshape(
                self.N_obs // self.J, self.J, raw_K)
        # ``K`` counts the intercept as a coefficient (get_beta slices it);
        # the design matrix still has ``raw_K`` columns.
        self.K = raw_K + int(self.fit_intercept)
        self.y = kwargs.get('y').reshape(self.N, self.J)
        # Validate inputs
        if self.J <= 1:
            raise ValueError("J must be greater than 1 (at least two ordinal categories).")
        if self.y.min() < 0 or self.y.max() >= self.J:
            raise ValueError("y must be in the range [0, J-1].")
        # Long format carries one row per case x alternative with a binary
        # choice indicator, i.e. one-hot rows. Anything else silently
        # corrupts the likelihood (each row must pick exactly one category).
        _row_sums = np.asarray(self.y, dtype=float).sum(axis=1)
        if not bool(np.all(np.isin(np.asarray(self.y).ravel(), [0, 1]))) \
                or not bool(np.allclose(_row_sums, 1.0)):
            raise ValueError(
                "OrderedLogitLong expects one-hot y rows (exactly one 1 per "
                f"case x {self.J} alternatives); got row sums "
                f"min={float(_row_sums.min()):.3g} max={float(_row_sums.max()):.3g}.")


        # Model parameters
        self.nparams = self.K + (self.J - 1)  # Betas + thresholds

        self.params = kwargs.get('start')
        if self.params is None:
            self.params = self.np.zeros(self.nparams, dtype=float)


        # Normalization
        self.normalize = kwargs.get('normalize', False)
        if self.normalize:
            self.normalize_data()

        # Distribution
        distr = kwargs.get('distr', 'logit')
        if distr == 'probit':
            self.distr = stats.norm
        elif distr == 'logit':
            self.distr = stats.logistic
        else:
            raise ValueError("Unsupported distribution: choose 'logit' or 'probit'.")

        # Intercept
        self.define_labels()


        #outputs
        self.stderr = np.zeros(self.nparams)
        self.signif_lb = np.zeros(self.nparams)
        self.signif_ub = np.zeros(self.nparams)
        self.pvalues = np.zeros(self.nparams)
        self.zvalues = np.zeros(self.nparams)

        # Undefined:
        self.loglik = None
        self.aic = None
        self.bic = None
        self.method = None

    ''' ---------------------------------------------------------- '''
    ''' Normalize Data                                             '''
    ''' ---------------------------------------------------------- '''
    def normalize_data(self):
        """
        Normalize the predictors (X) to the range [0, 1].
        """
        self.min_data = self.X.min(axis=0)
        self.max_data = self.X.max(axis=0)
        self.range_of_data = self.max_data - self.min_data
        self.X = (self.X - self.min_data) / self.range_of_data

    ''' ---------------------------------------------------------- '''
    ''' Define Labels                                              '''
    ''' ---------------------------------------------------------- '''
    def define_labels(self):
        """
        Define labels for coefficients and thresholds in the model.
        """
        self.labels = ["constant"] if self.fit_intercept else []
        self.labels += [str(v) for v in self.varnames]
        self.labels += [f"threshold_{i}/{i+1}" for i in range(1, self.J)]

    ''' ---------------------------------------------------------- '''
    ''' Extract Parameters                                         '''
    ''' ---------------------------------------------------------- '''
    def get_thresholds(self, params):
        """
        Extract ordered thresholds from the parameter vector.
        """

        #delta = params[self.K:]
        #get the last J - 1
        delta = params[-(self.J-1):]
        if self.delta_transform:
            # JAX's clip() does not accept a_min/a_max, and JAX arrays are
            # immutable.  Use a functional update when the backend exposes
            # ``.at``.
            lowered = self.np.maximum(delta[1:], 0.0)
            if hasattr(delta, 'at'):
                delta = delta.at[1:].set(lowered)
            else:
                delta = self.np.array(delta)
                delta[1:] = lowered
            #delta[0] = delta[0]-1
        return self.np.cumsum(delta)
        #return OrderedLogit.get_thresholds(self,params)
        #return np.cumsum(params[self.K:])

    def get_beta(self, params):
        """
        Extract beta coefficients from the parameter vector.
        """
        #return OrderedLogit.get_beta(self, params)
        return params[:self.K]

    ''' ---------------------------------------------------------- '''
    ''' Compute Latent Variable                                    '''
    ''' ---------------------------------------------------------- '''
    def compute_latent(self, X, beta):
        """
        Compute the latent variable Y* = X.beta.
        """
        #this is panel data now
        if self.fit_intercept:
            # Add intercept term to the latent variable
            beta_0 = beta[0]  # Intercept
            beta_rest = beta[1:]  # Other coefficients
            y_latent = beta_0 + X.dot(beta_rest)
        else:
            # No intercept, just compute X.beta
            y_latent = X.dot(beta)

        return y_latent

    ''' ---------------------------------------------------------- '''
    ''' Log-Likelihood                                             '''
    ''' ---------------------------------------------------------- '''
    # to do make

    def get_loglike_obs(self, params: np.ndarray)->np.ndarray:
        """
        Compute the log-likelihood for a model where U is (N, J, K).
        """
        thresholds = self.get_thresholds(params)  # Ordered thresholds
        beta = self.get_beta(params)  # Coefficients (shape: K)
        latent_utilities = self.compute_latent(self.X, beta) # (N, J)
        # Number of observations (N) and alternatives (J)


        # Define boundaries for ordinal categories
        cut = np.concatenate(([-np.inf], thresholds, [np.inf]))  # Add -inf and +inf
        low = cut[:-1] - latent_utilities  # Shape: (N, J)
        high = cut[1:] - latent_utilities  # Shape: (N, J)

        # Compute probabilities for all categories
        prob = self.prob_interval(low, high)
       # prob = self.distr.cdf(high) - self.distr.cdf(low)  # Shape: (N, J)
        prob = np.clip(prob, 1e-16, 1)  # Avoid log(0)


        # Select probabilities for observed categories.
        # self.y is one-hot over the J columns (long format: one row per
        # case x alternative). Fancy-indexing prob with the 2D y array
        # (prob[self.y]) produces an (N, J, J) tensor and sums N*J*J terms
        # instead of N -- weight by the indicator rows instead.
        w = np.asarray(self.y, dtype=float)
        chosen_probs = (prob * w).sum(axis=1)
        #chosen_probs_ = p
        # Compute log-likelihood
        loglik = np.log(chosen_probs)

        return loglik  # Return loglike_obs (N,)




    ''' ---------------------------------------------------------- '''
    ''' Fit Model                                                  '''
    ''' ---------------------------------------------------------- '''
    def fit(self, method='L-BFGS-B', start=None):
        """
        Fit the ordered logit model using optimization.

        Args:
            method (str): Optimization method (default: 'L-BFGS-B').
            start (array): Initial parameter values.


        """


        self.method = method
        if method == 'L-BFGS-B':
            self.delta_transform = False
            tol = 1e-8
            if start is None:
                start = [0] * self.nparams
                value = [0.2] * (self.J - 2)  # These are the deltas
                set_last_elements(start, self.J - 2, value)

            delta = self.np.ones(self.nparams) * tol
            # Layout is [K slopes | t1 level | J-2 increments]: the first
            # threshold is a level (unbounded, may be negative); only the
            # increments are bounded below. Bounding all J-1 threshold
            # params at >= 0 pins t1 at 0 whenever the true cut is negative.
            bounds_beta = [(-self.np.inf, self.np.inf)] * (self.K + 1)
            bounds_delta = [(minval, self.np.inf)] * (self.J - 2)
            # Plain lists of tuples: jax.numpy (self.np when _jax=True)
            # requires actual ndarrays for concatenate (as in OrderedLogit.fit).
            bounds = self.np.concatenate((self.np.array(bounds_beta), self.np.array(bounds_delta)))
            args = (delta,)  # Make sure this is a tuple by adding a comma
            result = minimize(fun=self.get_loglike_gradient, x0=start, args=args,
                                       method='L-BFGS-B', jac = True, tol=tol, bounds=bounds)

        else:
            if start is None:
                start = [0] * self.nparams
                value = [.2] * (self.J - 2)  # These are the deltas
                set_last_elements(start, self.J - 2, value)
                super(OrderedLogit, self).__setattr__('delta_transform', True)


            if start is None:
                start = self.params

            # Optimize log-likelihood
            result = minimize(
                fun=self.evaluate,
                x0=start,
                method=method,
                options={'disp': True}
            )

        # Store results
        self.params = result.x
        self.coeff_est = result.x
        self.converged = result.success
        self.loglik = -result.fun
        self.result = result
        self.post_process()

    ''' ---------------------------------------------------------- '''
    ''' Predict Categories                                         '''
    ''' ---------------------------------------------------------- '''
    def predict_category(self):
        """
        Predict ordinal categories based on the fitted model.
        """
        thresholds = self.get_thresholds(self.params)
        beta = self.get_beta(self.params)
        y_latent = self.compute_latent(self.X, beta)
        return np.digitize(y_latent, bins=thresholds, right=True)




class MixedOrderedLogit(OrderedLogitLong, MixedLogit):

    def __init__(self, **kwargs):
        super(OrderedLogitLong,self).__init__(**kwargs)
        #split the kwargs out
        super(MixedLogit, self).__init__()
        self.setup(**kwargs)
        #
        self.nparams = self.nparams + len(kwargs.get('randvars', []))
        self.init_fit = None

    def define_labels(self):
        #def define_labels(self):
         #   """
          #  Define labels for coefficients and thresholds in the model.
           # """
        #self.labels = ["constant"] if self.fit_intercept else []
        self.labels = [f"{i}" for i in self.varnames]
        #self.labels += [f"sd. {self.varnames[i]}" for i in range(0, self.K)]
        self.labels += [f"threshold_{i}/{i + 1}" for i in range(1, self.J)]

    def setup(self, **kwargs):
        #setup ordered
        #how to remove the mixedlogit setups
        ordered_kwargs = kwargs.copy()
        self.ids = kwargs.get('ids')
       # ordered_kwargs = [ok for ok in ordered_kwargs if ok in kwargs.items()]
        # Split kwargs for MixedLogit
        mixed_kwargs = kwargs.copy()
        #mixed_kwargs = [mk for mk in mixed_kwargs if mk in kwargs.items()]

        # Call parent setups with filtered kwargs
        #this got setup already
        #setup
        OrderedLogitLong.setup(self, **ordered_kwargs)
        OrderedLogitLong.fit(self)
        init_para = OrderedLogitLong.get_init_params(self)
        self.init_param = init_para
        #get initial_parms.

        '''args for mixed logit
        X, y, varnames=None, alts=None, isvars=None, transvars=None,
              transformation="boxcox", ids=None, weights=None, avail=None,
              randvars=None, panels=None, base_alt=None, fit_intercept=False,
              init_coeff=None, maxiter=2000, correlated_vars=None,
              n_draws=1000, halton=True, minimise_func=None,
              batch_size=None, halton_opts=None, ftol=1e-6,
              gtol=1e-6, return_hess=True, return_grad=True, method="bfgs",
              save_fitted_params=True, mnl_init=True,  fixed_thetas = None
              '''
        MixedLogit.setup(self, mixed_kwargs.get('X'), mixed_kwargs.get('y'), mixed_kwargs.get('varnames'),
                         kwargs.get('alts'), ids = mixed_kwargs.get('ids'), randvars = mixed_kwargs.get('randvars'), n_draws=200)
        print('cool')


    def fit(self):
        self.setup_fit()
        print('now to output the model')
        self.define_labels()
        self.summarise()

    def generate_draws(self, sample_size, n_draws, n_vars):
        """
        Generates random draws for the mixed logit model.

        Parameters:
            sample_size (int): Number of samples.
            n_draws (int): Number of draws per sample.
            n_vars (int): Number of variables.
        """
        if n_vars == 0:
            return self.np.ndarray((1,0,1))
        draws_s = Draws(k=n_vars, halton_opts=None)
        draws = draws_s.generate_draws(sample_size, n_draws, n_vars)
        return draws


    def setup_fit(self, start = None,
                  **kwargs):

        draws = self.generate_draws(self.N, self.n_draws,  self.Kr)
        drawstrans =   self.generate_draws(self.N, self.n_draws, self.Krtrans)
        self.draws, self.drawstrans = draws, drawstrans  # Record generated values
        if start == None:
            #aelf.param should be len(randvars)+len(varnames) +ncat
            start = [0] * self.nparams
            value = [1] * (self.J - 2)  # These are the deltas
            set_last_elements(start, self.J - 2, value)

        #now modify start
        delta_ends = self.init_param[-(self.J-2):]#the last (self.J - 2)of self.init_fit
        alpha_starts = self.init_param[:-(self.J-2)]

        start[:len(alpha_starts)] = alpha_starts

        # Replace the last part of `start` with `delta_ends`
        start[-len(delta_ends):] = delta_ends
        #now replace start first elements with alpha_start
        #now replace start last elements with delta_ends
        #start_starrrt = # the remaining coeff of previsog
        #now remain he start from longer start, and replace the ends of  start with delta_ends
        #result = start_start[:-len(delta_ends)] + delta_ends
        args = (self.X, self.y, self.panel_info, draws, drawstrans, self.weights, self.avail, self.batch_size)
        self.y_repeated = np.repeat(self.y, self.n_draws, axis=-1).astype(int)
        result = minimize(
            fun=self.get_loglik,
            x0=start,
            method='BFGS', args=args,
            options={'disp': True}
        )
        print(result.x)

    def init_mo(self, **kwargs):
        if self.init_fit is None:
            # TODO probs need to save kwargs fit for OG X Ordered
            if kwargs.get('init_fit', True):
                X = self.X_mnl
                y = self.y
                varnames = self.varnames
                ids = self.ids
                J = self.J

                moll = OrderedLogitLong(X=X,
                                        y=y,
                                        varnames=varnames,
                                        ids=ids,
                                        J=J,
                                        distr='logit',
                                        start=None,
                                        normalize=False,
                                        fit_intercept=False)
                # moll.setup(varnames=varnames)

                # Fit the model

                # moll.setup(X=X, y=y, ids=ids, varnames=varnames, isvars=isvars, alts=alt_var, fit_intercept=False)
                moll.fit(method='BFGS')
                # need to extract the coefficients from moll.fit(
                moll.report()


        #p = self.compute_probabilities()


    ''' ---------------------------------------------------------- '''
    ''' Function. Compute the log-likelihood and gradient          '''
    ''' ---------------------------------------------------------- '''

    def get_loglik(self, betas, X, y, panel_info, draws,
                            drawstrans, weights, avail, batch_size):
        # {
        """ Fixed and random parameters are handled separately to
        speed up the estimation and the results are concatenated.
        """
        # Segregating initial values to fixed betas (Bf),
        # random beta means (Br_b)
        # for both non-transformed and transformed variables
        # and random beta cholesky factors (chol)

        self.betas = betas  # save to display later
       # self.deltas = self.get_thresholds(betas)
        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
        if dev.using_gpu:
            betas = dev.convert_array_gpu(self.betas)
        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

        beta_segment_names = ["Bf", "Br_b", "chol", "Br_w", "Bftrans",
                              "flmbda", "Brtrans_b", "Brtrans_w", "rlmda"]
        iterations = [self.Kf, self.Kr, self.Kchol, self.Kbw, self.Kftrans,
                      self.Kftrans, self.Krtrans, self.Krtrans, self.Krtrans]
        var_list = self.split_betas(betas, iterations, beta_segment_names)

        Bf, Br_b, chol, Br_w, Bftrans, flmbda, Brtrans_b, Brtrans_w, rlmda = var_list.values()

        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
        if dev.using_gpu:  # {
            # UNUSED: Bf = dev.convert_array_gpu(Bf)
            # UNUSED: Br_b = dev.convert_array_gpu(Br_b)
            chol = dev.convert_array_gpu(chol)
            Br_w = dev.convert_array_gpu(Br_w)
            Bftrans = dev.convert_array_gpu(Bftrans)
            flmbda = dev.convert_array_gpu(flmbda)
            Brtrans_b = dev.convert_array_gpu(Brtrans_b)
            Brtrans_w = dev.convert_array_gpu(Brtrans_w)
            rlmda = dev.convert_array_gpu(rlmda)
        # }
        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

        chol_mat = self.construct_chol_mat(chol, Br_w, Brtrans_w)

        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
        if dev.using_gpu: chol_mat = dev.convert_array_gpu(chol_mat)
        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

        self.covariance_matrix = dev.np.matmul(chol_mat, np.transpose(chol_mat))
        self.covariance_matrix = dev.np.array(self.covariance_matrix)

        self.corr_mat = np.zeros_like(chol_mat)

        # Calculate the standard deviations from the diagonal elements of the covariance matrix
        diagonal_elements = np.diag(self.covariance_matrix)
        self.stdevs = np.sqrt(diagonal_elements)
        K = len(self.stdevs)
        for i in range(K):  # {
            for j in range(K):  # {
                if self.stdevs[i] == 0 or self.stdevs[j] == 0:
                    self.corr_mat[i, j] = np.nan  # or 0, or any value that is meaningful
                else:
                    self.corr_mat[i, j] = self.covariance_matrix[i, j] / (self.stdevs[i] * self.stdevs[j])
            # }
        # }

        full_batches = self.n_draws // self.batch_size  # Round down answer
        extra_batch = int(self.n_draws % self.batch_size != 0)  # Add one more batch if there's a remainder
        n_batches = full_batches + extra_batch

        #self.y_repeated = np.repeat(self.y, self.n_draws, axis=-1).astype(int)
        N = self.N

        # _, gr_b, gr_w, pch = np.zeros((N, self.Kf)), np.zeros((N, self.Kr)), np.zeros((N, self.Kr)), []  # Batch data

        _ = np.zeros((N, self.Kf))  # CONCEPTUAL ERROR. WHY CREATE IF NO NAME?
        gr_b = np.zeros((N, self.Kr))
        gr_w = np.zeros((N, self.Kr))
        g_all = np.zeros((N, len(betas)))
        pch = []  # Batch data
        for batch in range(n_batches):
            # {
            a = batch * batch_size
            b = a + batch_size
            draws_batch = draws[:, :, a:b]
            drawstrans_batch = drawstrans[:, :, a:b]

            # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
            if dev.using_gpu: draws_batch = dev.convert_array_gpu(draws_batch)
            # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

            self.chol_mat, self.var_list = chol_mat, var_list
            p = self.compute_probabilities(betas, X, panel_info, draws_batch, drawstrans_batch, avail, var_list,
                                           chol_mat) #N, P, J

            #pbatch = np.sum(p, axis = 2)
            #pch_batch = np.sum(y * p, axis=2)  # (N, P)
            #pch_batch = self.prob_product_across_panels(pch_batch, panel_info)

            # Thresholds to avoid divide by zero warnings
            pch_batch = truncate_lower(p, min_comp_val)

            # Observed probability minus predicted probability
            #ymp = y - p  # (N, P, J, R)

            pch.append(pch_batch)
        pch = np.concatenate(pch, axis=-1)
        #lik = pch.mean(axis=1)  # (N,)
        loglik = np.log(pch)
        if weights is not None: loglik = loglik * weights
        loglik = loglik.sum()
        return  -loglik



    def compute_probabilities(self, betas, X, panel_info, draws, drawstrans,
                              avail, var_list, chol_mat):
    # {
        # Creating random coeffs using Br_b, cholesky matrix and random draws
        # Estimating the linear utility specification (U = sum of Xb)
        Bf, Br_b, chol, Br_w, Bftrans, flmbda, Brtrans_b, Brtrans_w, rlmda = var_list.values()

        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
        # CONVERSIONS
        if dev.using_gpu:  # {
            Bf = dev.convert_array_gpu(Bf)
            Br_b = dev.convert_array_gpu(Br_b)
            chol = dev.convert_array_gpu(chol)  # NOT USED?
            Br_w = dev.convert_array_gpu(Br_w)  # NOT USED?
            Bftrans = dev.convert_array_gpu(Bftrans)
            flmbda = dev.convert_array_gpu(flmbda)
            Brtrans_b = dev.convert_array_gpu(Brtrans_b)
            Brtrans_w = dev.convert_array_gpu(Brtrans_w)
            rlmda = dev.convert_array_gpu(rlmda)
        # }
        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

        # INITIALISE
        XBf = np.zeros((self.N, self.P, self.J))
        XBr = np.zeros((self.N, self.P, self.J, self.batch_size))   # NOT USED?
        V = np.zeros((self.N, self.P, self.J, self.batch_size))     # NOT USED?

        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
        if dev.using_gpu:  # {
            XBf = dev.convert_array_gpu(XBf)
            XBr = dev.convert_array_gpu(XBr)
            V = dev.convert_array_gpu(V)
        # }
        # '''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

        if self.Kf != 0:
            Xf = X[:, :, :, self.fxidx]
            XBf = dev.cust_einsum('npjk,k -> npj', Xf, Bf)

        if self.Kr != 0:  # {
            tmp = dev.np.matmul(chol_mat[:self.Kr, :self.Kr], draws)

            Br = Br_b[None, :, None] + tmp
            # Br_b has dimension (Kr) and tmp has dimension (N, Kr, P*J)
            # First reshape Br, creating a first and third dimension so dimension (1, Kr, 1)
            # Second, compute Br[i,:,j] = tmp[i,:,j] + Br_b[0,:,0]  for all values of i and j

            Br = Draws().apply_distribution(Br, self.rvdist)
            self.Br = Br  # save Br to use later
            Xr = X[:, :, :, self.rvidx]
            XBr = dev.cust_einsum('npjk,nkr -> npjr', Xr, Br)  # (N, P, J, R)
            V = XBf[:, :, :, None] + XBr  # Add an extra dimension to XBf and then add XBr
        else:
            self.Br = Br_b[None, :, None]


        #  transformations for variables with fixed coeffs
        if self.Kftrans != 0:
        # {
            Xftrans = X[:, :, :, self.fxtransidx]
            Xftrans_lmda = self.trans_func(Xftrans, flmbda) # applying transformation
            Xftrans_lmda = truncate(Xftrans_lmda, -max_comp_val, max_comp_val)
            Xbf_trans = dev.cust_einsum('npjk,k -> npj', Xftrans_lmda, Bftrans) # Estimating the linear utility specificiation (U = sum XB)
            V += Xbf_trans[:, :, :, None]   # Combining utilities
        # }

        if self.Krtrans != 0:
        # {
            Brtrans = Brtrans_b[None, :, None] + drawstrans[:, 0:self.Krtrans, :] * Brtrans_w[None, :, None] # Creating the random coeffs
            Brtrans = self.apply_distribution(Brtrans, self.rvtransdist)
            self.Brtrans = Brtrans  # saving for later use
            Xrtrans = X[:, :, :, self.rvtransidx]
            Xrtrans_lmda = self.trans_func(Xrtrans, rlmda) # applying transformation
            Xrtrans_lmda = truncate(Xrtrans_lmda, -max_comp_val, max_comp_val)
            Xbr_trans = dev.cust_einsum('npjk,nkr -> npjr', Xrtrans_lmda, Brtrans)  # (N, P, J, R)
            V += Xbr_trans  # Combining utilities
        # }

        #self.compute_latent(X,)
        # Thresholds to avoid overflow warnings
        V = truncate(V, -max_exp_val, max_exp_val)
        delta = [0, 0, 0, 0]

        thresholds = self.get_thresholds(betas)# get deltas self.get_thresholds(params)  # Ordered thresholds
        #beta = self.get_beta(params)  # Coefficients (shape: K)
        latent_utilities = V  # (N,P, J, R)
        # Number of observations (N) and alternatives (J)

        #latent unitilities is (N, P, J, R)
        #whereas cuts is just (J+1)
        # Define boundaries for ordinal categories
        cut = np.concatenate(([-np.inf], thresholds, [np.inf]))  # Add -inf and +inf
        cut_b = cut[np.newaxis, np.newaxis,:-1, np.newaxis]
        #how to do this line
        low = cut[np.newaxis, np.newaxis,:-1, np.newaxis] - latent_utilities
        high = cut[np.newaxis, np.newaxis,1:, np.newaxis] -latent_utilities
        #high = cut[1:] - latent_utilities

        # Compute probabilities for all categories
        prob = self.prob_interval(low, high)
        # prob = self.distr.cdf(high) - self.distr.cdf(low)  # Shape: (N, J, J)
        prob = np.clip(prob, 1e-16, 1)  # Avoid log(0)

        # Select probabilities for observed categories
        # prob is N(n, J)
        #prob is N, P, J, R
        # whereas y is N, P, J, 1
        #if prob was N, P, J, 1 the following would work

        #chosen_probs = prob[self.y]
        # so how do i apply it to all R
        prob_r = prob.mean(axis = 3)
        #chosen_probs = np.take_along_axis(prob, self.y_repeated, axis=2) #should only get N, P, J
        alt_ = prob_r[self.y.squeeze(axis = -1)]
        return  alt_


    def get_loglike_obs(self, params: np.ndarray) -> np.ndarray:
        """
        Compute the log-likelihood for a model where U is (N, P, J, K).
        """
        thresholds = self.get_thresholds(params)  # Ordered thresholds
        beta = self.get_beta(params)  # Coefficients (shape: K)
        latent_utilities = self.compute_latent(self.X, beta)  # (N, J)
        # Number of observations (N) and alternatives (J)

        # Define boundaries for ordinal categories
        cut = np.concatenate(([-np.inf], thresholds, [np.inf]))  # Add -inf and +inf
        low = cut[:-1] - latent_utilities  # Shape: (N, J, J)
        high = cut[1:] - latent_utilities  # Shape: (N, J, J)

        # Compute probabilities for all categories
        prob = self.prob_interval(low, high)
        # prob = self.distr.cdf(high) - self.distr.cdf(low)  # Shape: (N, J)
        prob = np.clip(prob, 1e-16, 1)  # Avoid log(0)

        # Select probabilities for observed categories.
        # self.y is one-hot over the J columns; fancy-indexing prob with
        # the 2D y array (prob[self.y]) produces an (N, J, J) tensor --
        # weight by the indicator rows instead (as in OrderedLogitLong).
        w = np.asarray(self.y, dtype=float)
        chosen_probs = (prob * w).sum(axis=1)
        # chosen_probs_ = p
        # Compute log-likelihood
        loglik = np.log(chosen_probs)

        return loglik  # Return loglike_obs (N,)







''' ---------------------------------------------------------- '''
''' METAH                                                      '''
''' ---------------------------------------------------------- '''
# Fallback stream for callers that hand in no ``rng``. It is private to this
# module: the annealers here never draw from the process-wide ``np.random``
# stream, so seeding that stream cannot (and must not) make a run repeatable.
_DEFAULT_RNG = np.random.RandomState()


def _make_rng(rng=None):
    """Normalise a user-supplied random source into a legacy-style rng.

    Accepts ``None`` (module-private stream), an int seed, a
    ``numpy.random.RandomState`` or a ``numpy.random.Generator`` (wrapped in
    the legacy ``rand``/``randint`` shim).
    """
    if rng is None:
        return _DEFAULT_RNG
    if isinstance(rng, bool):
        raise TypeError(
            "rng must be None, an int seed or a numpy generator, not a bool"
        )
    if isinstance(rng, (int, np.integer)):
        return np.random.RandomState(int(rng))
    if isinstance(rng, np.random.Generator):
        # Imported lazily: search.py imports this module, so a module-level
        # import would be circular.
        try:
            from .search import _GeneratorShim
        except ImportError:  # loose-script import
            from search import _GeneratorShim
        return _GeneratorShim(rng)
    return rng


# Maximize objective assumed!
def accept_change(current: float, proposed: float, t: float, rng=None):
    if proposed > current:
        return True
    else:
        delta = proposed - current  # delta > 0 => How much better the solution is
        ln_prob = delta / t
        return np.log(_make_rng(rng).random()) < ln_prob
# }


# MAY NOT BE VALID FOR NEW THRESHOLDING APPROACH - TO CHECK !!!!!!!!
class SA_ORDLOG_FIT():
# {
    def __init__(self, mod: OrderedLogit, maxiter: int, rng=None):
    # {
        self.mod = mod
        self.rng = _make_rng(rng)
        self.step = 0
        self.tI = 10
        self.tF = 0.001
        self.t = self.tI
        self.rate = np.exp((1.0 / (maxiter - 1)) * np.log(self.tF / self.tI));
        self.maxiter = maxiter
        self.improved_best =  False

        # Starting beta. Set beta[1], beta[2], ... as 1
        self.current = np.zeros_like(mod.params)
        self.current[1: self.mod.K + 1] = 1  # Index: [1], [2], ..., [K]

        # Starting threshold. Set thresholds as [0, delt, 2*delt, ...]
        # for index: [K+1], [K+2], ..., [N-1]
        N = self.mod.nparams
        delta = 0.1
        temp = 0
        for i in range(self.mod.K+1, N):
            self.current[i] = temp
            temp += delta

        self.best = np.copy(self.current)
        self.current_score = self.evaluate(self.current)
        self.best_score = self.current_score
    # }

    def restore_best(self):
        self.current = np.copy(self.best)
        self.current_score = self.best_score

    def perturb_beta(self):
    # {
        cand = np.copy(self.current)
        ub = 1 + self.mod.K
        index = self.rng.randint(0, ub)
        delta = self.rng.uniform(-2,2)
        cand[index] += delta
        candidate_score = self.evaluate(cand)
        if accept_change(self.current_score, candidate_score, self.t, self.rng):
            self.current = np.copy(cand)
            self.current_score = candidate_score
            self.update_best()
    # }

    def perturb_threshold(self):
    # {
        cand = np.copy(self.current)
        ub = len(cand)
        lb = ub - self.mod.J + 1
        index = self.rng.randint(lb, ub)
        delta = self.rng.uniform(-1,1)
        cand[index] += delta

        # Perform correction:
        for i in range(lb, ub-1):
        # {
            if cand[i] > cand[i+1]:
                temp = cand[i]
                cand[i] = cand[i+1]
                cand[i+1] = temp
        # }

        score = self.evaluate(cand)
        if accept_change(self.current_score, score, self.t, self.rng):
        # {
            self.current = cand
            self.current_score = score
            self.update_best()
        # }
    # }

    def local_search(self, eps=0.1, max_iter=1):
    # {
        step_size = 0.1
        for _ in range(max_iter):
        # {
            for i in range (len(self.current)):
            # {
                param = np.copy(self.current)
                param[i] += step_size
                score = self.evaluate(param)
                if score < self.current_score:
                # {
                    self.current = param
                    self.current_score = score
                    self.update_best()
                # }

                param = np.copy(self.current)
                param[i] -= step_size
                if score < self.current_score:
                # {
                    self.current = param
                    self.current_score = score
                    self.update_best()
# }
# }


''' ---------------------------------------------------------- '''
''' CLASS FOR EXPLODED LOGIT (RANK-ORDERED LOGIT)              '''
''' ---------------------------------------------------------- '''

class ExplodedLogit:
    """
    Exploded Logit (Rank-Ordered Logit) Model.
    
    Models ranked choice data by "exploding" each ranking into a sequence
    of conditional multinomial logit choices. Supports origin-conditioned
    availability (available alternatives vary by origin/decision-maker).
    
    Theory
    ------
    For a ranking A > B > C from choice set {A, B, C}, the exploded logit
    represents this as:
    
        P(A > B > C) = P(A | {A,B,C}) * P(B | {B,C}) * P(C | {C})
    
    Each conditional choice is a standard MNL with the available set
    shrinking after each selection.
    
    With origin conditioning, the available set can vary by origin
    (e.g., different transport modes available in different zones).
    
    Parameters
    ----------
    X : array-like, shape (n_obs, n_vars)
        Alternative-specific attributes in long format (each row = one alternative).
    y : array-like, shape (n_obs,)
        Choice indicator (1 = chosen at that position, 0 = not chosen).
    ids : array-like, shape (n_obs,)
        Panel/observation identifiers.
    ranks : array-like, shape (n_obs,)
        Rank position (1 = first choice, 2 = second choice, etc.).
    alt_var : array-like, shape (n_obs,)
        Alternative identifiers.
    origin_var : array-like, shape (n_obs,), optional
        Origin identifiers for availability conditioning.
    avail : array-like, shape (n_obs,), optional
        Binary availability (1 = available, 0 = not).
    varnames : list[str]
        Names of explanatory variables.
    """
    
    # BETA: the exploded-choice construction, parameter recovery, gradient/
    # finite-difference agreement, covariance/inference and conditional
    # probability invariants are validated, and ``fit`` reports convergence
    # honestly; there is no public probability or prediction API yet.
    __status__ = "BETA"

    def __init__(self, X, y, ids, ranks, alt_var, origin_var=None, avail=None,
                 varnames=None, fit_intercept=False, maxiter=2000,
                  ftol=1e-6, gtol=1e-6, _jax=None):
        import numpy as np
        # None follows the global default engine (numba -> numpy, no JAX).
        self._jax, self.np = resolve_jax_backend(_jax)
        warn_if_experimental(self)
        self.X = self.np.asarray(X, dtype=float)
        self.y = self.np.asarray(y, dtype=float)
        self.ids = self.np.asarray(ids)
        self.ranks = self.np.asarray(ranks, dtype=int)
        self.alt_var = self.np.asarray(alt_var)
        self.origin_var = self.np.asarray(origin_var) if origin_var is not None else None
        self.avail = self.np.asarray(avail, dtype=float) if avail is not None else self.np.ones_like(y, dtype=float)
        self.varnames = varnames or [f"x{i}" for i in range(self.X.shape[1])]
        self.fit_intercept = fit_intercept
        self.maxiter = maxiter
        self.ftol = ftol
        self.gtol = gtol
        
        # Pre-compute exploded choice situations
        self._build_exploded_choices()
        
        # Initialize parameters
        self.K = self.X.shape[1] + int(fit_intercept)
        self.J = int(self.np.max(self.alt_var)) + 1  # Total alternatives
        self.params = self.np.zeros(self.K)
        self.reg_penalty = 0.0
        self.l1_penalty = 0.0
        
    def _build_exploded_choices(self):
        """Build exploded choice situations from ranked data."""
        unique_ids = self.np.unique(self.ids)
        exploded_rows = []
        
        for uid in unique_ids:
            mask = self.ids == uid
            # Get choices for this individual
            indiv_ranks = self.ranks[mask]
            indiv_alts = self.alt_var[mask]
            indiv_X = self.X[mask]
            indiv_avail = self.avail[mask]
            indiv_origin = self.origin_var[mask] if self.origin_var is not None else None
            
            # Sort by rank
            sort_idx = self.np.argsort(indiv_ranks)
            indiv_ranks = indiv_ranks[sort_idx]
            indiv_alts = indiv_alts[sort_idx]
            indiv_X = indiv_X[sort_idx]
            indiv_avail = indiv_avail[sort_idx]
            if indiv_origin is not None:
                indiv_origin = indiv_origin[sort_idx]
            
            # Build exploded sequence: for each rank, available = remaining alternatives
            # Map every alternative to *its own* design row.  ``available``
            # shrinks as ranks are consumed, so its position no longer indexes
            # ``indiv_X`` (which stays aligned with ``indiv_alts``); reading X
            # by position assigned rank-2+ alternatives the wrong attributes.
            row_of_alt = {int(a): indiv_X[i] for i, a in enumerate(indiv_alts)}
            origin_of_alt = ({int(a): indiv_origin[i] for i, a in enumerate(indiv_alts)}
                             if indiv_origin is not None else None)

            available = indiv_alts.copy()
            for r_idx, (rank, alt) in enumerate(zip(indiv_ranks, indiv_alts)):
                # Only include if available
                if not indiv_avail[r_idx]:
                    continue
                
                # Create choice situation for this rank
                # Available alternatives = those not yet chosen
                chosen_mask = self.np.isin(available, self.np.asarray([alt]))  # current choice
                unchosen_mask = ~chosen_mask
                
                # Add rows for available alternatives at this rank
                for a_idx, a in enumerate(available):
                    if a in indiv_alts[r_idx:]:  # still available
                        avail_val = 1 if a == alt else 0
                        # Find the row in original data for this alternative
                        orig_mask = (self.ids == uid) & (self.alt_var == a)
                        orig_idx = self.np.where(orig_mask)[0]
                        if len(orig_idx) > 0:
                            exploded_rows.append({
                                'uid': uid,
                                'rank': int(rank),
                                'alt': a,
                                'chosen': int(a == alt),
                                'X': row_of_alt[int(a)],
                                'origin': origin_of_alt[int(a)] if origin_of_alt is not None else None,
                                'avail': 1
                            })
                
                # Remove chosen alternative from available set
                available = available[unchosen_mask]
        
        # Convert to arrays
        self.exploded = exploded_rows
        self.n_exploded = len(exploded_rows)
        
        # Build design matrices
        self.exploded_X = self.np.array([r['X'] for r in exploded_rows])
        self.exploded_y = self.np.array([r['chosen'] for r in exploded_rows])
        self.exploded_ids = self.np.array([r['uid'] for r in exploded_rows])
        self.exploded_ranks = self.np.array([r['rank'] for r in exploded_rows])
        self.exploded_alts = self.np.array([r['alt'] for r in exploded_rows])
        
        # Add intercept if needed
        if self.fit_intercept:
            self.exploded_X = self.np.column_stack([
                self.np.ones(self.n_exploded),
                self.exploded_X
            ])
            self.K = self.exploded_X.shape[1]
        else:
            self.K = self.exploded_X.shape[1]
    
    def _loglik(self, beta):
        """Log-likelihood for exploded logit."""
        # Utility for each alternative
        V = self.exploded_X @ beta
        
        # Group by choice situation (id + rank)
        # For each (uid, rank), compute softmax over available alternatives
        loglik = 0.0
        for uid in self.np.unique(self.exploded_ids):
            for rank in self.np.unique(self.exploded_ranks[self.exploded_ids == uid]):
                mask = (self.exploded_ids == uid) & (self.exploded_ranks == rank)
                if not self.np.any(mask):
                    continue
                V_sit = V[mask]
                y_sit = self.exploded_y[mask]
                # Log-sum-exp trick
                maxV = self.np.max(V_sit)
                expV = self.np.exp(V_sit - maxV)
                probs = expV / self.np.sum(expV)
                chosen_idx = self.np.where(y_sit == 1)[0]
                if len(chosen_idx) > 0:
                    loglik += self.np.log(probs[chosen_idx[0]] + 1e-10)
        
        # Regularization
        if self.reg_penalty > 0:
            loglik -= self.reg_penalty * self.np.sum(self.np.square(beta))
        if self.l1_penalty > 0:
            loglik -= self.l1_penalty * self.np.sum(self.np.abs(beta))
        
        return loglik
    
    def _grad(self, beta):
        """Gradient of log-likelihood."""
        V = self.exploded_X @ beta
        grad = self.np.zeros_like(beta)
        
        for uid in self.np.unique(self.exploded_ids):
            for rank in self.np.unique(self.exploded_ranks[self.exploded_ids == uid]):
                mask = (self.exploded_ids == uid) & (self.exploded_ranks == rank)
                if not self.np.any(mask):
                    continue
                V_sit = V[mask]
                y_sit = self.exploded_y[mask]
                X_sit = self.exploded_X[mask]
                
                maxV = self.np.max(V_sit)
                expV = self.np.exp(V_sit - maxV)
                probs = expV / self.np.sum(expV)
                
                # Gradient: X' * (y - probs)
                grad += self.np.sum((y_sit - probs)[:, None] * X_sit, axis=0)
        
        if self.reg_penalty > 0:
            grad -= 2 * self.reg_penalty * beta
        if self.l1_penalty > 0:
            grad -= self.l1_penalty * self.np.sign(beta)
        
        return grad
    
    def fit(self, method='BFGS', start=None):
        """Fit the exploded logit model."""
        if start is None:
            start = self.np.zeros(self.K)
        
        from scipy.optimize import minimize
        
        def neg_loglik(b):
            return -self._loglik(b)
        
        def neg_grad(b):
            return -self._grad(b)
        
        key = str(method).upper()
        options = {'maxiter': int(self.maxiter), 'disp': False}
        if key in ('L-BFGS-B', 'TNC', 'SLSQP'):
            options['ftol'] = self.ftol
            options['gtol'] = self.gtol
        elif key in ('BFGS', 'CG', 'NEWTON-CG'):
            # ``ftol`` is not an option of these solvers; passing it only
            # earned an OptimizeWarning on every fit.
            options['gtol'] = self.gtol

        result = minimize(
            fun=neg_loglik,
            x0=start,
            method=method,
            jac=neg_grad if key in ('BFGS', 'L-BFGS-B', 'CG', 'NEWTON-CG') else None,
            options=options
        )
        
        self.params = result.x
        self.converged = result.success
        self.shrinkage_penalty = float(
            self.reg_penalty * np.sum(np.square(result.x))
            + self.l1_penalty * np.sum(np.abs(result.x)))
        self.ranking_cost = self.shrinkage_penalty
        self.loglik = float(-result.fun) + self.shrinkage_penalty
        self.result = result
        self._compute_se()
        return self
    
    def _compute_se(self):
        """Compute standard errors via Hessian."""
        from scipy.optimize import approx_fprime
        eps = 1e-6
        hess = approx_fprime(self.params, self._grad, eps)
        try:
            cov = self.np.linalg.inv(-hess + 1e-8 * self.np.eye(self.K))
            self.stderr = self.np.sqrt(self.np.diag(cov))
            self.zvalues = self.params / self.stderr
            from scipy import stats
            self.pvalues = 2 * (1 - stats.norm.cdf(self.np.abs(self.zvalues)))
        except Exception:
            self.stderr = self.np.ones_like(self.params)
            self.zvalues = self.np.zeros_like(self.params)
            self.pvalues = self.np.ones_like(self.params)
    
    def get_coeff(self):
        return self.params
    
    def report(self):
        """Print model summary."""
        import pandas as pd
        df = pd.DataFrame({
            'Variable': ['Intercept'] + self.varnames if self.fit_intercept else self.varnames,
            'Coefficient': self.params,
            'StdErr': self.stderr,
            'z-value': self.zvalues,
            'p-value': self.pvalues
        })
        print(df.to_string(index=False))
        print(f"\nLog-likelihood: {self.loglik:.4f}")
        print(f"Converged: {self.converged}")
        print(f"N exploded choice situations: {self.n_exploded}")
        # }
    # }


''' ---------------------------------------------------------- '''
''' CLASS FOR MIXED EXPLODED LOGIT (RANK-ORDERED LOGIT)        '''
''' ---------------------------------------------------------- '''

class MixedExplodedLogit(ExplodedLogit):
    """Mixed exploded (rank-ordered) logit with random coefficients.

    The exploded choice situations come from ``ExplodedLogit`` (one row per
    available alternative at each rank, carrying that alternative's own
    attributes).  Random coefficients are integrated by simulation: for case
    ``n`` and draw ``r`` the conditional logit probabilities of that case's
    ranks multiply into ``L_nr``, and

        log P_n = log( (1/R) sum_r L_nr ).

    Draws are per case, so every rank of a case shares one coefficient vector;
    integrating rank by rank would treat the ranking as independent choices
    and is not the rank-ordered likelihood.

    Parameter vector
    ----------------
    ``[b_0, ..., b_{K-1}, chol_0, ..., chol_{Kchol-1}]``: one coefficient per
    design column (``intercept`` first when ``fit_intercept``), then the lower
    triangle of the Cholesky factor of the random coefficients' covariance.
    A random column's mean *is* its coefficient, so no attribute is
    parameterised twice.  ``randvars`` selects the random columns.

    Limitations
    -----------
    * Only normal (``'n'``) and log-normal (``'ln'``) random coefficients are
      supported; other distributions raise ``ValueError``.
    * Estimation requires JAX (``_jax=False`` raises), because the simulated
      likelihood and its gradient are jitted.
    * Standard errors are the observed-information inverse of the unpenalised
      likelihood; penalties affect the estimates but not the covariance.

    Status: ``BETA``.  Parameter recovery, the zero-heterogeneity invariant
    and gradient/finite-difference agreement are tested in
    ``tests/test_numerical_validation.py``; there is no public probability or
    prediction API and no independent covariance validation test yet.
    """

    __status__ = "BETA"

    _SUPPORTED_DISTS = ("n", "ln")

    def __init__(self, X, y, ids, ranks, alt_var, randvars,
                 origin_var=None, avail=None, varnames=None,
                 distributions=None, n_draws=1000, halton_opts=None,
                 fit_intercept=False, maxiter=2000, ftol=1e-6, gtol=1e-6,
                 reg_penalty=0.5, l1_penalty=0.1, sd_penalty=0.001,
                 draw_seed=0, _jax=None):
        if _jax is False:
            raise RuntimeError(
                "MixedExplodedLogit evaluates its simulated likelihood with "
                "JAX; construct it with _jax=None (default) or _jax=True.")
        super().__init__(X=X, y=y, ids=ids, ranks=ranks, alt_var=alt_var,
                         origin_var=origin_var, avail=avail,
                         varnames=varnames, fit_intercept=fit_intercept,
                         maxiter=maxiter, ftol=ftol, gtol=gtol, _jax=_jax)

        self.randvars = dict(randvars or {})
        self.randvar_names = [v for v in self.varnames if v in self.randvars]
        self.randvar_dists = [self.randvars[v] for v in self.randvar_names]
        self.distributions = list(distributions or self.randvar_dists)
        self.n_draws = int(n_draws)
        self.halton_opts = dict(halton_opts or {'antithetic': True,
                                                'shuffled': True})
        self.draw_seed = int(draw_seed)
        self.reg_penalty = float(reg_penalty)
        self.l1_penalty = float(l1_penalty)
        self.sd_penalty = float(sd_penalty)

        self._setup_random_params()
        self._prepare_exploded_index()
        self._generate_draws()
        self._prepared = False
        self._nll_jit = None
        self._vg_jit = None
        self._grad_jit = None
        self._hessian_jit = None

    # -- setup -----------------------------------------------------------
    def _setup_random_params(self):
        """One coefficient per design column, then the Cholesky factor."""
        names = (['intercept'] if self.fit_intercept else []) + list(self.varnames)
        unknown = [v for v in self.randvars if v not in self.varnames]
        if unknown:
            raise ValueError(f"randvars names not in varnames: {unknown}")
        bad = [d for d in self.randvar_dists if d not in self._SUPPORTED_DISTS]
        if bad:
            raise ValueError(
                f"unsupported random-parameter distribution(s) {bad}; "
                f"MixedExplodedLogit supports {list(self._SUPPORTED_DISTS)}")

        self.coef_names = names
        self.K = len(names)
        self.Kr = len(self.randvar_names)
        self.rand_idx = np.array([names.index(v) for v in self.randvar_names],
                                 dtype=np.int32)
        self.is_ln = np.array([d == 'ln' for d in self.randvar_dists], dtype=bool)
        self.Kchol = self.Kr * (self.Kr + 1) // 2
        self.nparams = self.K + self.Kchol

        # Positions of the Cholesky diagonal inside the flattened triangle.
        self._chol_diag = (np.cumsum(np.arange(1, self.Kr + 1)) - 1
                           if self.Kr else np.array([], dtype=int))

        self.params = np.zeros(self.nparams)
        self.params[self.rand_idx] = 0.1
        if self.Kr:
            self.params[self.K + self._chol_diag] = 0.5

        bounds = [(-np.inf, np.inf)] * self.K
        diag = set(int(i) for i in self._chol_diag)
        for i in range(self.Kchol):
            bounds.append((1e-8, np.inf) if i in diag else (-np.inf, np.inf))
        self.bounds = np.array(bounds, dtype=float)

    def _prepare_exploded_index(self):
        """Case index, (case, rank) group index and one-hot vector for JAX."""
        ids = np.asarray(self.exploded_ids)
        ranks = np.asarray(self.exploded_ranks)
        _, panel = np.unique(ids, return_inverse=True)
        keys = np.stack([panel, ranks], axis=1)
        _, group = np.unique(keys, axis=0, return_inverse=True)

        self._panel = panel.astype(np.int32)
        self._group = group.astype(np.int32)
        self._n_groups = int(group.max()) + 1 if group.size else 0
        self._n_cases = int(panel.max()) + 1 if panel.size else 0
        self._onehot = np.asarray(self.exploded_y, dtype=float)
        self._X = np.asarray(self.exploded_X, dtype=float)

    def _generate_draws(self):
        """Reproducible Halton draws, inverse-CDF transformed per case."""
        from scipy.special import ndtri
        from scipy.stats import qmc

        if self.Kr == 0 or self.n_draws <= 0:
            self.draws = np.empty((self._n_cases, 0, self.Kr))
            return

        antithetic = (bool(self.halton_opts.get('antithetic', False))
                      and self.n_draws % 2 == 0)
        n_base = self.n_draws // 2 if antithetic else self.n_draws
        sampler = qmc.Halton(
            d=self.Kr, scramble=bool(self.halton_opts.get('shuffled', True)),
            seed=self.draw_seed)
        u = sampler.random(n=self._n_cases * n_base).reshape(
            self._n_cases, n_base, self.Kr)
        draws = ndtri(np.clip(u, 1e-12, 1.0 - 1e-12))
        if antithetic:
            draws = np.concatenate([draws, -draws], axis=1)
        self.draws = draws

    # -- simulated likelihood -------------------------------------------
    @staticmethod
    def _jax_negloglik(theta, X, onehot, panel, group, n_groups, n_cases,
                       draws, rand_idx, is_ln, K, Kr):
        """Negative simulated rank-ordered log-likelihood (unpenalised)."""
        import jax.numpy as jnp
        from jax.scipy.special import logsumexp

        R = draws.shape[1]
        base = theta[:K]
        chol = jnp.zeros((Kr, Kr)).at[jnp.tril_indices(Kr)].set(theta[K:])
        means = base[rand_idx]

        # L @ xi for every case and draw, then the distribution transform.
        xi = jnp.einsum('nrk,lk->nrl', draws, chol)
        beta_r = means[None, None, :] + xi
        beta_r = jnp.where(is_ln[None, None, :], jnp.exp(beta_r), beta_r)
        delta = beta_r - means[None, None, :]

        # Utility of every exploded row under every draw of its case.
        V = (X @ base)[:, None] + jnp.einsum(
            'mk,mrk->mr', X[:, rand_idx], delta[panel])

        # Masked log-softmax inside each (case, rank) choice situation.
        # Start the scatter-max at -inf, not 0: a group whose utilities are
        # all negative would otherwise keep a maximum of zero, exp(V) would
        # underflow for very negative utilities, and log(sum) would be -inf.
        gmax = jnp.full((n_groups, R), -jnp.inf).at[group].max(V)
        gsum = jnp.zeros((n_groups, R)).at[group].add(
            jnp.exp(V - gmax[group]))
        logp = V - (gmax[group] + jnp.log(gsum[group]))

        # Product over ranks is a sum of log-probabilities within a case.
        ll = jnp.zeros((n_cases, R)).at[panel].add(onehot[:, None] * logp)
        return -jnp.sum(logsumexp(ll, axis=1) - jnp.log(R))

    def _prepare(self):
        """Trace inputs and closures.  Nothing is compiled until first use."""
        if self._prepared:
            return
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        kernel_args = (
            jnp.asarray(self._X), jnp.asarray(self._onehot),
            jnp.asarray(self._panel), jnp.asarray(self._group),
            self._n_groups, self._n_cases, jnp.asarray(self.draws),
            jnp.asarray(self.rand_idx), jnp.asarray(self.is_ln),
            self.K, self.Kr,
        )
        diag_idx = jnp.asarray(self._chol_diag)
        K, Kr = self.K, self.Kr
        reg, l1, sdp = self.reg_penalty, self.l1_penalty, self.sd_penalty

        def negloglik(theta):
            return self._jax_negloglik(theta, *kernel_args)

        def penalised(theta):
            coefs = theta[:K]
            penalty = (0.5 * reg * jnp.sum(coefs ** 2)
                       + l1 * jnp.sum(jnp.abs(coefs)))
            if Kr:
                penalty = penalty + sdp * jnp.sum(theta[K:][diag_idx] ** 2)
            return negloglik(theta) + penalty

        self._negloglik = negloglik
        self._penalised = penalised
        self._prepared = True

    # Each transform is built (and therefore compiled) only when the caller
    # needs it: ``_loglik`` must not pay for the Hessian, and a model that is
    # never fitted must not compile at all.
    def _nll_fn(self):
        if self._nll_jit is None:
            import jax
            self._prepare()
            self._nll_jit = jax.jit(self._negloglik)
        return self._nll_jit

    def _value_grad_fn(self):
        if self._vg_jit is None:
            import jax
            self._prepare()
            self._vg_jit = jax.jit(jax.value_and_grad(self._penalised))
        return self._vg_jit

    def _grad_fn(self):
        if self._grad_jit is None:
            import jax
            self._prepare()
            self._grad_jit = jax.jit(jax.grad(self._negloglik))
        return self._grad_jit

    def _hessian_fn(self):
        if self._hessian_jit is None:
            import jax
            self._prepare()
            self._hessian_jit = jax.jit(jax.hessian(self._negloglik))
        return self._hessian_jit

    def _objective(self, theta):
        import jax.numpy as jnp
        value, grad = self._value_grad_fn()(
            jnp.asarray(np.asarray(theta, dtype=float)))
        return float(value), np.asarray(grad, dtype=float)

    def _loglik(self, theta):
        """Unpenalised simulated log-likelihood at ``theta``."""
        import jax.numpy as jnp
        return -float(self._nll_fn()(
            jnp.asarray(np.asarray(theta, dtype=float))))

    def _grad(self, theta):
        """Gradient of the penalised log-likelihood."""
        return -np.asarray(self._objective(theta)[1], dtype=float)

    # -- estimation ------------------------------------------------------
    def fit(self, method='L-BFGS-B', start=None):
        """Maximise the simulated likelihood (L-BFGS-B by default)."""
        from time import time as _now
        from scipy.optimize import minimize

        theta0 = (np.asarray(self.params, dtype=float) if start is None
                  else np.asarray(start, dtype=float))

        key = str(method).upper()
        options = {'maxiter': int(self.maxiter), 'disp': False}
        bounds = None
        if key in ('L-BFGS-B', 'TNC', 'SLSQP'):
            options['ftol'] = self.ftol
            options['gtol'] = self.gtol
            bounds = [tuple(b) for b in self.bounds]
        elif key in ('BFGS', 'CG'):
            # ``ftol`` is not a BFGS option; passing it only earns a warning.
            options['gtol'] = self.gtol

        self.fit_start_time = _now()
        result = minimize(self._objective, theta0, jac=True, method=method,
                          bounds=bounds, options=options)

        self.result = result
        self.params = np.asarray(result.x, dtype=float)
        self.loglik = self._loglik(self.params)
        self.converged = bool(result.success)
        self.nit = int(getattr(result, 'nit', 0))
        self._compute_covariance()
        return self

    @staticmethod
    def _invert_information(H):
        """Invert an information matrix, refusing singular/indefinite ones."""
        H = (np.asarray(H, dtype=float) + np.asarray(H, dtype=float).T) / 2.0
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

    def _finite_difference_hessian(self, theta):
        import jax.numpy as jnp
        eps = 1e-5
        columns = []
        for i in range(self.nparams):
            step = np.zeros_like(theta)
            step[i] = eps
            gp = np.asarray(self._grad_fn()(jnp.asarray(theta + step)))
            gm = np.asarray(self._grad_fn()(jnp.asarray(theta - step)))
            columns.append((gp - gm) / (2 * eps))
        return np.column_stack(columns)

    def _compute_covariance(self):
        """Observed-information covariance at the estimate, penalties excluded."""
        import jax.numpy as jnp
        from scipy.stats import norm

        try:
            H = np.asarray(self._hessian_fn()(jnp.asarray(self.params)),
                          dtype=float)
            self.Hinv = self._invert_information(H)
            self.covariance_status = 'observed'
            self.covariance_message = ''
        except Exception as exc:
            try:
                H = self._finite_difference_hessian(self.params)
                self.Hinv = self._invert_information(H)
                self.covariance_status = 'finite_difference'
                self.covariance_message = f"Autodiff information failed: {exc}"
            except Exception as fallback:
                self.Hinv = None
                self.covariance_status = 'failed'
                self.covariance_message = (
                    f"Autodiff: {exc}; finite difference: {fallback}")

        if self.Hinv is None:
            # Never substitute fake standard errors for a failed covariance.
            self.stderr = np.full(self.nparams, np.nan)
            self.zvalues = np.full(self.nparams, np.nan)
            self.pvalues = np.full(self.nparams, np.nan)
        else:
            self.stderr = np.sqrt(np.clip(np.diag(self.Hinv), 0.0, None))
            with np.errstate(divide='ignore', invalid='ignore'):
                self.zvalues = np.where(self.stderr > 0,
                                        self.params / self.stderr, np.nan)
            self.pvalues = np.where(np.isfinite(self.zvalues),
                                    2 * (1 - norm.cdf(np.abs(self.zvalues))),
                                    np.nan)
        self.signif_lb = self.params - 1.96 * self.stderr
        self.signif_ub = self.params + 1.96 * self.stderr

    def _compute_se(self):
        self._compute_covariance()

    # -- reporting -------------------------------------------------------
    def get_random_coeff_names(self):
        names = list(self.coef_names)
        if self.Kr:
            rows, cols = np.tril_indices(self.Kr)
            for r, c in zip(rows, cols):
                if r == c:
                    names.append(f"sd_{self.randvar_names[r]}")
                else:
                    names.append(
                        f"chol_{self.randvar_names[r]}_{self.randvar_names[c]}")
        return names

    def report(self):
        """Print the coefficient table and fit summary."""
        import pandas as pd
        names = self.get_random_coeff_names()[:self.nparams]
        df = pd.DataFrame({
            'Variable': names,
            'Coefficient': self.params,
            'StdErr': self.stderr,
            'z-value': self.zvalues,
            'p-value': self.pvalues,
        })
        print(df.to_string(index=False))
        print(f"\nLog-likelihood: {self.loglik:.4f}")
        print(f"Converged: {self.converged} (status: {self.covariance_status})")
        print(f"N exploded choice situations: {self.n_exploded}")
        print(f"N draws: {self.n_draws}   Cases: {self._n_cases}")


''' ---------------------------------------------------------- '''
''' METAH                                                      '''
''' ---------------------------------------------------------- '''
class SA_ORDLOG():
# {
    def __init__(self, X, y, J, maxiter: int, rng=None):
    # {
        # Ordered logit parameters
        self.varnames = X.columns.tolist()
        self.X = np.asarray(X)  # The explanatory variables only
        self.y = y
        self.J = J
        self.N = X.shape[0]  # Total number of observations (samples)
        self.K = X.shape[1]  # Total number of predictors
        self.rng = _make_rng(rng)
        self.mod = OrderedLogit(X=X, y=y, J=J, distr='logit', start=None, fit_intercept=True)

        # SA specific parameters
        # MEMORY: the archive memoises spec -> loglik so repeated specs skip
        # the expensive refit. It used to be an unbounded dict, so a long run
        # retained one entry per distinct predictor mask (2**K in the limit).
        # It is now an LRU-bounded OrderedDict; evicting an entry only costs a
        # future refit, never correctness. Set
        # SEARCHLIBRIUM_ORDLOG_ARCHIVE_MAX=0 to restore unbounded behaviour.
        self.archive = OrderedDict()
        self.archive_maxsize = int(
            os.environ.get("SEARCHLIBRIUM_ORDLOG_ARCHIVE_MAX", "50000"))
        self.tI = 100
        self.tF = 0.001
        self.t = self.tI
        self.rate = np.exp((1.0 / (maxiter - 1)) * np.log(self.tF / self.tI));
        self.maxiter = maxiter
        self.current = np.zeros(self.mod.K, dtype=int)  # Current selection of predictors; 1 => include, 0 => exclude
        self.best = np.copy(self.current)
        self.current_score = self.evaluate(self.current)
        self.best_score = self.current_score
    # }

    def evaluate(self, solution):
    # {
        chosen = [index for index, value in enumerate(solution) if value == 1]
        X = self.X[:, chosen]  # Grab specific columns of self.X
        names = [self.varnames[i] for i in chosen]# Grab specific names
        self.mod.revise_specification(len(chosen), X, names) # Revise the ordered logit model
        self.mod.fit()
        return self.mod.loglik
    # }

    def restore_best(self, eval=True):
        self.current = np.copy(self.best)
        self.current_score = self.best_score
        self.evaluate(self.current)

    def update_best(self):
        if self.current_score > self.best_score:
            self.best_score = self.current_score
            self.best = np.copy(self.current)

    def perturb(self):
    # {
        cand = np.copy(self.current)

        pert = self.rng.randint(3) # Choose a perturbation type
        if pert == 0: # FLip
            i = self.rng.randint(0, self.K)
            cand[i] = 1 - cand[i] # Flip 0 to 1 or 1 to 0

        if pert == 1: # Add
            options = [i for i in range(self.K) if cand[i] == 0]
            if len(options) > 0:
                i = self.rng.randint(0, len(cand))
                cand[i] = 1

        if pert ==2: # Remove
            options = [i for i in range(self.K) if cand[i] == 1]
            if len(options) > 0:
                i = self.rng.randint(0, len(cand))
                cand[i] = 0

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        key = tuple(cand)  # Hash the array
        if key not in self.archive:
            candidate_score = self.evaluate(cand)
            self.archive[key] = self.mod.loglik  # Record array
        else:
            print("Solution already seen")
            candidate_score = self.archive[key]

        # LRU touch + bounded eviction (see archive_maxsize above).
        self.archive.move_to_end(key)
        _amax = getattr(self, "archive_maxsize", 0)
        while _amax and len(self.archive) > _amax:
            self.archive.popitem(last=False)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        if accept_change(self.current_score, candidate_score, self.t, self.rng):
        # {
            self.current = np.copy(cand)
            self.current_score = candidate_score
            self.update_best()
        # }
    # }

    def run(self):
    # {
        noimpr = 0
        for iter in range(self.maxiter):
        # {
            prev_best = self.best_score
            self.perturb()
            self.t = self.t * self.rate  # Revise temperature
            nb = np.sum(self.current)
            nb_best = np.sum(self.best)
            message = "t={:.5f}: current={:.5f}({}), best={:.5f}({})".format(self.t,self.current_score,nb,self.best_score,nb_best)
            print(message)

            if self.best_score <= prev_best: noimpr += 1
            if noimpr >= 10:
                print("restore best")
                self.restore_best(False)
                noimpr = 0
        # }
        self.restore_best()
        return self.best, self.best_score, self.mod
    # }
# }