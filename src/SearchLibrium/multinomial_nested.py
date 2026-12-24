

try:
    from multinomial_logit import*
except ImportError:
    from .multinomial_logit import *

import numpy as np

from addicty import Dict
class NestedLogit(MultinomialLogit):
    """
    Nested Logit Model (inherits from MultinomialLogit).
    Handles nested structure of alternatives.
    """

    # Inherits a STABLE estimator but has no numerical validation of its own.
    __status__ = "BETA"

    def __init__(self, _jax = None):
        super(NestedLogit, self).__init__(_jax)
        self.descr = "Nested Logit"

        # Dynamically set the backend once during initialization.
        # self._jax is already resolved by the base class (None follows the
        # global default engine: numba -> numpy backend, no JAX import).
        if self._jax:
            try:
                import jax
                jax.config.update("jax_enable_x64", True)  #
                import jax.numpy as jnp
                from jax import grad, jacfwd, jit, lax, vmap
                from scipy.optimize import  minimize
                self.np = jnp  # Assign JAX's NumPy-like module
                self.jaxgrad = grad
                self.vmap = vmap
                self.lax = lax
                self.jacfwd = jacfwd
                self.jit = jit
                from jaxopt import ScipyMinimize
                from scipy.stats import norm
                self.jaxoptmin = ScipyMinimize
                self.minimize = minimize
            except ImportError:
                import warnings as _warnings
                _warnings.warn(
                    "JAX backend requested but jax/jaxopt is not importable; "
                    "falling back to the numpy backend.")
                self._jax = False
        if not self._jax:
            import numpy as np
            from scipy.optimize import minimize
            self.np = np  # Assign standard NumPy
            self.minimize = minimize

    def __getstate__(self):
        """Define what is pickled/deepcopied."""
        state = self.__dict__.copy()
        # ❌ Remove unpickleable runtime JAX/Numpy attributes
        for key in [
            "np",
            "jaxgrad",
            "vmap",
            "lax",
            "jacfwd",
            "jit",
            "jaxoptmin",
            "minimize",
        ]:
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        """Restore normal state and reinitialize backend."""
        self.__dict__.update(state)
        # Re-import the right modules based on _jax flag
        if getattr(self, "_jax", False):
            try:
                import jax
                jax.config.update("jax_enable_x64", True)
                import jax.numpy as jnp
                from jax import grad, jacfwd, jit, lax, vmap
                from jaxopt import ScipyMinimize
                from scipy.optimize import minimize

                self.np = jnp
                self.jaxgrad = grad
                self.vmap = vmap
                self.lax = lax
                self.jacfwd = jacfwd
                self.jit = jit
                self.jaxoptmin = ScipyMinimize
                self.minimize = minimize
            except ImportError:
                self._jax = False
        if not getattr(self, "_jax", False):
            import numpy as np
            from scipy.optimize import minimize

            self.np = np
            self.minimize = minimize

    def setup(self, X, y, varnames=None, isvars=None, alts=None, ids=None,
              nests=None, lambdas=None, fit_intercept=False, **kwargs):
        """
        Setup the Nested Logit model.
        """
        super().setup(X, y, varnames=varnames, isvars=isvars, alts=alts, ids=ids,
                      fit_intercept=fit_intercept, **kwargs)



        if not nests or not isinstance(nests, dict):
            raise ValueError("`nests` must be a dictionary with nest names as keys and alternatives as values.")
        self.nests = nests
        self.nest_names = list(nests.keys())  # Keep the order of nests

        if lambdas is None:
            self.lambdas = {nest: 1.0 for nest in nests}  # Default lambdas = 1.0
        else:
            if set(lambdas.keys()) != set(nests.keys()):
                raise ValueError("`lambdas` must have the same keys as `nests`.")
            self.lambdas = lambdas

        self.num_nests = len(nests)  # Number of nests
        extra_betas = self.np.ones(self.num_nests)  # Initialize extra betas (default: zeros)
        self.betas = self.np.concatenate([self.betas, extra_betas])

        #print(f"Initial betas (including nest-specific): {self.betas}")

    def compute_probabilities(self, betas, X, avail):

        """
        Compute choice probabilities for a 3D feature matrix (N, J, K).
        """
        # Ensure X is 3D: (N, J, K)



        if len(X.shape) != 3:
            raise ValueError(f"X must be 3D (N, J, K). Got shape: {X.shape}")

        N, J, K = X.shape  # Extract dimensions




        num_features = K
        thetas = betas[num_features:]  # Extract lambda coefficients for nests
        lambdas = 1 / (1 + np.exp(-thetas))  #DEBUG transformation added
        betas_X = betas[:num_features]  # Extract coefficients for features

        # Compute utilities: U = X @ betas (broadcast dot product over alternatives)
        utilities = self.np.einsum('njk,k->nj', X, betas_X)  # Shape: (N, J)

        # Initialize inclusive values for each nest
        inclusive_values = []
        for nest, lamba in zip(self.nests.values(), lambdas):


            # Validate indices
            if any(idx >= utilities.shape[1] for idx in nest):
                raise ValueError(f"Invalid indices in nest {nest}. Utilities shape: {utilities.shape}")

            # Compute utilities for the current nest
            utilities_nest = utilities[:, nest] / lamba

            # Apply log-sum-exp trick
            max_utilities_nest = self.np.max(utilities_nest, axis=1, keepdims=True)  # Shape: (N, 1)
            log_sum_exp = max_utilities_nest + \
                          self.np.log(self.np.sum(self.np.exp(utilities_nest - max_utilities_nest), axis=1, keepdims=True))
            inclusive_value =  log_sum_exp.squeeze()  # Remove extra dimension
            inclusive_values.append(inclusive_value)

        # Ensure inclusive_values is not empty
        if not inclusive_values:
            print("No inclusive values were calculated. Check the following:")
            print(f"Nests: {self.nests}")
            print(f"Utilities shape: {utilities.shape}")
            print(f"Lambdas: {lambdas}")
            raise ValueError("No inclusive values were calculated. Check nest definitions and utilities.")
        inclusive_values = self.np.column_stack(inclusive_values)  # Shape: (N, num_nests)

        # Compute upper-level probabilities
        scaled_inclusive_values = inclusive_values * lambdas  # Element-wise multiplication
        max_scaled_inclusive_values = self.np.max(scaled_inclusive_values, axis=1, keepdims=True)
        upper_probs = self.np.exp(scaled_inclusive_values - max_scaled_inclusive_values) / self.np.sum(
            self.np.exp(scaled_inclusive_values - max_scaled_inclusive_values), axis=1, keepdims=True
        )  # Shape: (N, num_nests)

        # Compute lower-level probabilities
        lower_probs = self.np.zeros_like(utilities)  # Shape: (N, J)
        for nest, lamba, upper_prob in zip(self.nests.values(), lambdas, upper_probs.T):
            utilities_nest = utilities[:, nest] / lamba

            # Apply log-sum-exp trick in the exponentiation step
            max_utilities_nest = self.np.max(utilities_nest, axis=1, keepdims=True)
            exp_utilities = self.np.exp(utilities_nest - max_utilities_nest)
            nest_probs = exp_utilities / self.np.sum(exp_utilities, axis=1, keepdims=True)

            lower_probs[:, nest] = nest_probs * upper_prob[:, self.np.newaxis]

        # Apply availability masks if provided
        if avail is not None:
            lower_probs *= avail

        return lower_probs

    def setup(self, X, X_nest=None, y=None, varnames=None, isvars=None,
              alts=None, ids=None, nests=None, lambdas=None,
              fit_intercept=False, **kwargs):
        """
        Setup the Nested Logit model. 2 level
        """

        super().setup(X, y, varnames=varnames, isvars=isvars, alts=alts, ids=ids,
                      fit_intercept=fit_intercept, **kwargs)

        if self._jax:
            import jax.numpy as np
        else:
            import numpy as np


        if X_nest is not None:
            nest_var = X_nest.shape[1]
            if type(X_nest) != np.ndarray:
                X_nest = X_nest.values
            N, J, K = self.X.shape
            self.X_nest = X_nest.reshape(N, J, nest_var)
            X_nest = self.np.zeros((N, len(nests), nest_var))
            for i, alt_idx in enumerate(nests.values()):
                if self._jax:
                    X_nest = X_nest.at[:, i, :].set(self.X_nest[:, alt_idx[0], :])
                else:
                    X_nest[:, i, :] = self.X_nest[:, alt_idx[0], :]

            self.X_nest = X_nest
        else:
            self.X_nest = None

        if not nests or not isinstance(nests, dict):
            raise ValueError("`nests` must be a dictionary with nest names as keys and alternatives as values.")
        self.nests = nests
        self.nest_names = list(nests.keys())  # Keep the order of nests

        if lambdas is None:
            self.lambdas = {nest: 1.0 for nest in nests}  # Default lambdas = 1.0
        else:
            if set(lambdas.keys()) != set(nests.keys()):
                raise ValueError("`lambdas` must have the same keys as `nests`.")
            self.lambdas = lambdas

        self.num_nests = len(nests)  # Number of nests

        extra_betas = self.np.ones(self.num_nests)  # Initialize extra betas (default: zeros)

        self.betas = self.np.concatenate([self.betas, extra_betas])

        # print(f"Initial betas (including nest-specific): {self.betas}")

    def compute_probabilities(self, betas, X, avail):

        # import pdb; pdb.set_trace()
        """
        Compute choice probabilities for a 3D feature matrix (N, J, K).
        """
        # Ensure X is 3D: (N, J, K)

        # pdb.set_trace()
        X_nest = self.X_nest

        if len(X.shape) != 3:
            raise ValueError(f"X must be 3D (N, J, K). Got shape: {X.shape}")

        N, J, K = X.shape  # Extract dimensions

        if self.X_nest is not None:
            F = self.X_nest.shape[2]
        else:
            F = 0

        num_beta = K - F

        num_beta_nest = K

        thetas = betas[num_beta_nest:]  # Extract lambda coefficients for nests
        lambdas = 1 / (1 + self.np.exp(-thetas)) #TODO debug trick
        betas_X = betas[:num_beta]  # Extract coefficients for features
        betas_X_nest = betas[num_beta:num_beta_nest]

        X_lower = X[:, :, :num_beta]

        # Compute utilities: U = X @ betas (broadcast dot product over alternatives)

        utilities = self.np.einsum('njk,k->nj', X_lower, betas_X)  # Shape: (N, J)

        if self.X_nest is not None:
            utilities_Upper = self.np.einsum('njk,k->nj', X_nest, betas_X_nest)
            max_utilities_Upper = self.np.max(utilities_Upper, axis=1, keepdims=True)
            Reg_utilities_Upper = utilities_Upper - max_utilities_Upper
        else:
            utilities_Upper = 0
            max_utilities_Upper = 0
            Reg_utilities_Upper = 0

        # Initialize inclusive values for each nest
        inclusive_values = []
        for nest, lamba in zip(self.nests.values(), lambdas):

            # Validate indices
            if any(idx >= utilities.shape[1] for idx in nest):
                raise ValueError(f"Invalid indices in nest {nest}. Utilities shape: {utilities.shape}")

            # Compute utilities for the current nest
            utilities_nest = utilities[:, nest] / lamba

            # Apply log-sum-exp trick
            max_utilities_nest = self.np.max(utilities_nest, axis=1, keepdims=True)  # Shape: (N, 1)
            log_sum_exp = max_utilities_nest + \
                          self.np.log(self.np.sum(self.np.exp(utilities_nest - max_utilities_nest), axis=1, keepdims=True))
            inclusive_value = log_sum_exp.squeeze()  # Remove extra dimension
            inclusive_values.append(inclusive_value)

        # Ensure inclusive_values is not empty
        if not inclusive_values:
            print("No inclusive values were calculated. Check the following:")
            print(f"Nests: {self.nests}")
            print(f"Utilities shape: {utilities.shape}")
            print(f"Lambdas: {lambdas}")
            raise ValueError("No inclusive values were calculated. Check nest definitions and utilities.")
        inclusive_values = self.np.column_stack(inclusive_values)  # Shape: (N, num_nests)

        # pdb.set_trace()
        # Compute upper-level probabilities
        scaled_inclusive_values = inclusive_values * lambdas  # Element-wise multiplication
        max_scaled_inclusive_values = self.np.max(scaled_inclusive_values, axis=1, keepdims=True)
        upper_probs = self.np.exp(Reg_utilities_Upper + (scaled_inclusive_values - max_scaled_inclusive_values)) / self.np.sum(
            self.np.exp(Reg_utilities_Upper + (scaled_inclusive_values - max_scaled_inclusive_values)), axis=1, keepdims=True
        )  # Shape: (N, num_nests)

        # Compute lower-level probabilities
        lower_probs = self.np.zeros_like(utilities)  # Shape: (N, J)
        for nest, lambd, upper_prob in zip(self.nests.values(), lambdas, upper_probs.T):
            utilities_nest = utilities[:, nest] / lambd

            # Apply log-sum-exp trick in the exponentiation step
            max_utilities_nest = self.np.max(utilities_nest, axis=1, keepdims=True)
            exp_utilities = self.np.exp(utilities_nest - max_utilities_nest)
            nest_probs = exp_utilities / self.np.sum(exp_utilities, axis=1, keepdims=True)

            if self._jax:
                lower_probs = lower_probs.at[:, nest].set(nest_probs * upper_prob[:, self.np.newaxis])
            else:
                lower_probs[:, nest] = nest_probs * upper_prob[:, self.np.newaxis]


        # Apply availability masks if provided
        if avail is not None:
            lower_probs *= avail

        return lower_probs


    def fit(self, **kwargs):
        self.jac = False
        args = (kwargs.get('betas', self.betas), kwargs.get('X', self.X), self.y, self.weights, self.avail,
                self.maxiter, self.ftol, self.gtol, self.jac, self.return_hess)
        result = self.optimizer(*args)  # Unpack the tuple and apply the optimizer




        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Save predicted and observed probabilities to display in summary
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        p = self.compute_probabilities(result.x, self.X, self.avail)
        self.ind_pred_prob = p
        self.choice_pred_prob = p
        self.pred_prob = self.np.mean(p, axis=0)  # Compute: pred_prob[j] = average(p[:,j])
        # }

        sample_size = self.X.shape[0]  # Code shortcut for next line
        # print('better name')

        self.post_process(result, self.Xnames, sample_size)


    def summarise(self, file=None):
        # Append nest-specific coefficient names
        if hasattr(self, 'nests') and isinstance(self.nests, dict):
            nest_coeffs = [f"lambda_{nest}" for nest in self.nests.keys()]
            #nest_coeffs = [x for x in nest_coeffs if isinstance(x, (int, float, np.floating))]
           # nest_coeffs = self.np.array(nest_coeffs, dtype=float)
            #nest_coeffs = 1 / (1 + self.np.exp(-nest_coeffs))
           # nest_coeffs = self.np.array(nest_coeffs)
           # nest_coeffs = 1 / (1 + self.np.exp(-nest_coeffs))
            self.coeff_names = np.concatenate([self.coeff_names, nest_coeffs])
        num_nests = len(self.lambdas)
        num_features = len(self.coeff_est) - num_nests

        beta_est = np.array(self.coeff_est[:num_features])
        theta_est = np.array(self.coeff_est[num_features:])
        beta_se = np.array(self.stderr[:num_features])
        theta_se = np.array(self.stderr[num_features:])

        # --- transform thetas to lambdas ---
        lambda_est = 1 / (1 + np.exp(-theta_est))
        lambda_se = self.np.abs(lambda_est * (1 - lambda_est)) * theta_se  # delta method

        # --- reassemble ---
        self.coeff_est = np.concatenate([beta_est, lambda_est])
        self.stderr = np.concatenate([beta_se, lambda_se])
        self.zvalues = self.np.clip(self.coeff_est / self.stderr, 0, 50)
        from scipy.stats import norm
        self.pvalues = 2 * (1 - norm.cdf(self.np.abs(self.zvalues)))
        super().summarise(file = file)




    def get_loglik_and_gradient(self, betas, X, y, weights, avail):
        """
        Compute log-likelihood and gradient for a 3D feature matrix (N, J, K).

        Parameters:
            betas: self.np.ndarray
                Coefficients for features and lambda values (size: K + num_nests).
            X: self.np.ndarray
                Feature matrix of shape (N, J, K).
            y: self.np.ndarray
                Binary choice matrix of shape (N, J).
            weights: self.np.ndarray or None
                Optional weights for observations (size: N).
            avail: self.np.ndarray or None
                Availability mask of shape (N, J).

        Returns:
            Tuple: (negative log-likelihood, negative gradient)
        """
        N, J, K = X.shape  # Extract dimensions
        num_features = K
        thetas = betas[num_features:]  # Extract lambda coefficients (size: num_nests)
        lambdas = 1 / (1 + self.np.exp(-thetas))
        # Compute probabilities using all betas
        p = self.compute_probabilities(betas, X, avail)  # Shape: (N, J)

        # Compute log-likelihood
        chosen_probs = self.np.sum(y * p, axis=1)  # Select probabilities for chosen alternatives
        chosen_probs = self.np.clip(chosen_probs, 1e-10, None)  # Avoid log(0)
        loglik = self.np.sum(self.np.log(chosen_probs))  # Sum over all observations

        # Apply weights (if provided)
        if weights is not None:
            loglik = self.np.sum(weights[:, 0] * self.np.log(chosen_probs))  # Weighted log-likelihood

        # Initialize gradient computation
        grad = None
        if self.return_grad:
            # Residuals (observed - predicted probabilities)
            ymp = y - p  # Shape: (N, J)

            # Gradient for feature coefficients (betas_X)
            grad_X = self.np.einsum('njk,nj->k', X, ymp)  # Shape: (K)

            # Gradient for lambda coefficients
            grad_lambdas = []  # Will store gradients for each lambda
            for nest, lambd in zip(self.nests.values(), lambdas):
                # Compute utilities for the current nest using full betas
                utilities_nest = self.np.einsum('njk,k->nj', X[:, nest, :], betas[:K]) / lambd

                # Apply log-sum-exp trick
                max_utilities_nest = self.np.max(utilities_nest, axis=1, keepdims=True)  # Shape: (N, 1)
                exp_utilities = self.np.exp(utilities_nest - max_utilities_nest)  # Shape: (N, |nest|)
                log_sum_exp = max_utilities_nest + self.np.log(
                    self.np.sum(exp_utilities, axis=1, keepdims=True)
                )  # Shape: (N, 1)

                # Inclusive value
                inclusive_value = log_sum_exp.squeeze()  # Shape: (N,)

                # Gradient of inclusive value with respect to lambda
                d_inclusive_value_d_lambda = (
                                                    -1/ lambd**2
                                                     * self.np.sum(
                                                 (exp_utilities * utilities_nest) / self.np.sum(exp_utilities, axis=1,
                                                                                           keepdims=True), axis=1)
                                             )

                # Gradient for lambda: combine residuals with inclusive value term
                grad_lambda = self.np.sum(
                    self.np.sum(ymp[:, nest], axis=1) * d_inclusive_value_d_lambda
                )
                grad_lambdas.append(grad_lambda)

            # Combine gradients for feature coefficients and lambda coefficients
            grad_lambdas = self.np.array(grad_lambdas)  # Shape: (num_nests)
            grad = self.np.concatenate([grad_X, grad_lambdas])  # Shape: (K + num_nests)

        # Return negative log-likelihood and gradient
        return (-loglik, -grad) if self.return_grad else (-loglik,)

    def get_loglik_and_gradient(self, betas, X, y, weights, avail, return_opg=False):
        """
        Compute log-likelihood, gradient, and optionally the outer product of gradients (OPG).

        Parameters:
            betas: self.np.ndarray
                Coefficients for features and lambda values (size: K + num_nests).
            X: self.np.ndarray
                Feature matrix of shape (N, J, K).
            y: self.np.ndarray
                Binary choice matrix of shape (N, J).
            weights: self.np.ndarray or None
                Optional weights for observations (size: N).
            avail: self.np.ndarray or None
                Availability mask of shape (N, J).
            return_opg: bool
                If True, also return the outer product of gradients (OPG).

        Returns:
            Tuple: (negative log-likelihood, negative gradient, [optional: OPG])
        """
        
        N, J, K = X.shape  # Extract dimensions
        num_features = K
        thetas = betas[num_features:]  # Extract lambda coefficients (size: num_nests)
        lambdas = 1 / (1 + np.exp(-thetas))
        # Compute probabilities using all betas
        p = self.compute_probabilities(betas, X, avail)  # Shape: (N, J)

        # Compute log-likelihood
        chosen_probs = self.np.sum(y * p, axis=1)  # Select probabilities for chosen alternatives
        chosen_probs = self.np.clip(chosen_probs, 1e-10, None)  # Avoid log(0)
        loglik = self.np.sum(self.np.log(chosen_probs))  # Sum over all observations

        # Apply weights (if provided)
        if weights is not None:
            loglik = self.np.sum(weights[:, 0] * self.np.log(chosen_probs))  # Weighted log-likelihood

        # Initialize gradient computation
        grad = None
        opg = None  # Outer product of gradients
        if self.return_grad:
            
            
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # grad_X for Nested Logit
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            V = self.np.einsum('njk,k->nj', X, betas[:num_features])  # Utilities V_ij            
            grad_X =self.np.zeros((1,num_features))  # Initialize 
            grad_X_obs = self.np.zeros((N, num_features))         
            
            # Precompute nest utilities and their derivatives
            dV_nest = {}  # dV_g / dbeta_k for each nest g
            V_nest_vals = []  # To compute V_root later

            for nest_name, alt_indices in self.nests.items():
                lambda_val = lambdas[list(self.nests.keys()).index(nest_name)]
                V_sub = V[:, alt_indices] / lambda_val
                V_max = self.np.max(V_sub, axis=1, keepdims=True)  # Shape: (N, 1)
                V_max = self.np.where(self.np.isfinite(V_max), V_max, 0.0)
                exp_term = self.np.exp(V_sub-V_max)
                if avail is not None:
                    exp_term *= avail[:, alt_indices]                      

                sum_exp = self.np.sum(exp_term, axis=1, keepdims=True)
                sum_exp = self.np.where(sum_exp == 0, 1e-20, sum_exp)
                logS=V_max+self.np.log(sum_exp)
                P_nest=exp_term/sum_exp                 
                dV_nest[nest_name] = self.np.einsum('njk,nj->nk', X[:, alt_indices, :], P_nest)
                

                # Store V_g for root calculation
                V_g = lambda_val *logS
                V_nest_vals.append(V_g)

            # Compute V_root and dV_root/dbeta_k
            V_nest_vals = self.np.column_stack(V_nest_vals)  # Shape: (N, num_nests)
            V_nest_max= self.np.max(V_nest_vals, axis=1, keepdims=True)
            V_nest_max = self.np.where(self.np.isfinite(V_nest_max), V_nest_max, 0.0)
            exp_V_root = self.np.exp(V_nest_vals-V_nest_max)
            sum_exp_V_root = self.np.sum(exp_V_root, axis=1, keepdims=True)
            P_nest_root = exp_V_root / sum_exp_V_root  # P(g|root)

            dV_root_dbeta = self.np.zeros((N,num_features))

            
            for idx, nest_name in enumerate(self.nests.keys()):                
                dV_root_dbeta += P_nest_root[:, idx:idx+1] * dV_nest[nest_name]
            
            
            # For each individual, compute gradient for chosen alternative
            for i in range(N):
                chosen_alt = self.np.where(y[i, :] == 1)[0][0]
                chosen_nest = None
                for nest_name, alts in self.nests.items():
                    if chosen_alt in alts:
                        chosen_nest = nest_name
                        break

                if chosen_nest is None:
                    raise ValueError(f"Chosen alternative {chosen_alt} not found in any nest.")

                lambda_g = lambdas[list(self.nests.keys()).index(chosen_nest)]

                # Gradient ln P_ij respect to beta_k
                
                term1 = (X[i, chosen_alt, :] - dV_nest[chosen_nest][i]) / lambda_g
                term2 = dV_nest[chosen_nest][i] - dV_root_dbeta[i]
                dlogP_dbeta = term1 + term2
                
                grad_X += dlogP_dbeta

                grad_X_obs[i, :] = dlogP_dbeta
                

            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # grad_lambdas for Nested Logit
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            grad_lambdas = self.np.zeros(len(lambdas))
            grad_lambdas_obs = self.np.zeros((N, len(lambdas)))
            
            nest_names = list(self.nests.keys())
            G = len(nest_names)

            # Precompute per-nest quantities: P(k|g), sum_PV_g, logS_g, IV_g
            P_k_given = {}          # dict: nest_name -> (N, m_g) matrix
            sumPV_per_nest = {}     # dict: nest_name -> (N,) vector: sum_k P(k|g) * V_k
            logS_per_nest = {}      # dict: nest_name -> (N,) vector: log S_g
            IV = self.np.zeros((N, G))   # IV[i, g_idx] = lambda_g * logS_g[i]
            
            for idx, nest_name in enumerate(nest_names):
                alt_indices = self.nests[nest_name]

                lambda_val = float(lambdas[idx])
                V_sub = V[:, alt_indices] / lambda_val
                V_max = self.np.max(V_sub, axis=1, keepdims=True)  # Shape: (N, 1)
                exp_term = self.np.exp(V_sub-V_max)            # shape (N, m_g)
                if avail is not None:
                    exp_term = exp_term * avail[:, alt_indices]
                sum_exp = self.np.sum(exp_term, axis=1, keepdims=True)           # shape (N, 1)
                sum_exp = self.np.where(sum_exp == 0.0, 1e-20, sum_exp)
                logS=V_max.squeeze()+self.np.log(sum_exp[:, 0])
                P = exp_term / sum_exp                                      # shape (N, m_g)
                P_k_given[nest_name] = P                            

                sumPV = self.np.sum(P * V[:, alt_indices], axis=1)             # shape (N,)
                sumPV_per_nest[nest_name] = sumPV

                                            
                logS_per_nest[nest_name] = logS    # shape (N,)

                IV[:, idx] = lambda_val * logS

                max_IV = self.np.max(IV, axis=1, keepdims=True)          # (N,1)
                max_IV = self.np.where(self.np.isfinite(max_IV), max_IV, 0.0)
            
            # T per individual (sum of IVs across nests)
            T = self.np.sum(self.np.exp(IV-max_IV), axis=1, keepdims=True)   # shape (N,)
            T = self.np.where(T == 0.0, 1e-20, T)

            P_nests_matrix = self.np.exp(IV-max_IV) / T

            # Compute per-individual contributions
            for i in range(N):
                chosen_alt = self.np.where(y[i, :] == 1)[0][0]
                # Nest of chosen alternative
                chosen_nest_idx = None
                for idx, (name, alts) in enumerate(self.nests.items()):
                    if chosen_alt in alts:
                        chosen_nest_idx = idx
                        chosen_nest_name = name
                        break
                if chosen_nest_idx is None:
                    raise ValueError(f"Chosen alternative {chosen_alt} not found in any nest.")


                lambda_g = float(lambdas[chosen_nest_idx])
                V_j = [i, chosen_alt]                                # V_{A1}
                sumPV_g = sumPV_per_nest[chosen_nest_name][i]       # Σ_k P(k|A) V_k
                logS_g = logS_per_nest[chosen_nest_name][i]        # ln S_A
                T_i = T[i]

                # TERM 1: ( sumPV_g - V_j ) / lambda_g^2
                term1 = (sumPV_g - V_j ) / (lambda_g ** 2)

                # TERM 2: (1 - P) * ( ln S_g - sumPV_g / lambda_g )                
                P_m = P_nests_matrix[i, chosen_nest_idx]
                term2 = (1.0 - P_m) * (logS_g - sumPV_g / lambda_g)

                dlogP_dlambda = term1 + term2

                # Gradient contributrion for choosen Nest

                grad_lambdas[chosen_nest_idx] += dlogP_dlambda
                grad_lambdas_obs[i, chosen_nest_idx] = dlogP_dlambda
                



                # Gradient contributrion for NON choosen Nest
                for h_idx, h_name in enumerate(nest_names):
                    if h_idx != chosen_nest_idx:
                        lambda_h = lambdas[h_idx]
                        logS_h = logS_per_nest[h_name][i]        # ln S_{ih}
                        sumPV_h = sumPV_per_nest[h_name][i]    # E_h[V] = sum_k P(k|h) * V_k
                        P_h = P_nests_matrix[i, h_idx]                 # P(i,h)
                        dlogh_dlambda = - P_h * (logS_h - (sumPV_h / lambda_h))
                        grad_lambdas[h_idx] += dlogh_dlambda
                        grad_lambdas_obs[i, h_idx] = dlogh_dlambda

                
            grad = self.np.concatenate([grad_X.reshape(-1), grad_lambdas])  # Shape: (K + num_nests)

            
            # Compute gradient per observation for OPG
            if return_opg:
                               
                # Concatenate per-observation gradients
                gradients_per_obs = self.np.concatenate([grad_X_obs, grad_lambdas_obs], axis=1)  # Shape: (N, K + num_nests)

                # Compute Outer Product of Gradients
                self.gradients_per_obs=gradients_per_obs
                self.opg_mat = self.gradients_per_obs.T @ self.gradients_per_obs
                #var_cov_matrix_opg = self.np.linalg.inv(self.opg_mat)

                # Extract standard errors
                #standard_errors_opg = self.np.sqrt(self.np.diag(var_cov_matrix_opg))

                mean_g = gradients_per_obs.mean(axis=0, keepdims=True)  # shape (1,P)
                centered = gradients_per_obs - mean_g
                opg = centered.T @ centered
                #TODO inspect if good.
                #opg = gradients_per_obs.T @ gradients_per_obs  # Shape: (K + num_nests, K + num_nests)


        # Return negative log-likelihood, gradient, and optionally OPG
        if return_opg:            
                       
            return (-loglik, -grad, opg) if self.return_grad else (-loglik, opg)

        else:
            return (-loglik, -grad) if self.return_grad else (-loglik)

    def get_loglik_and_gradient(self, betas, X, y, weights, avail, return_opg=False, Test=None):
        """
        Compute log-likelihood, gradient, and optionally the outer product of gradients (OPG).

        Parameters:
            betas: self.np.ndarray
                Coefficients for features and lambda values (size: K + num_nests).
            X: self.np.ndarray
                Feature matrix of shape (N, J, K).
            y: self.np.ndarray
                Binary choice matrix of shape (N, J).
            weights: self.np.ndarray or None
                Optional weights for observations (size: N).
            avail: self.np.ndarray or None
                Availability mask of shape (N, J).
            return_opg: bool
                If True, also return the outer product of gradients (OPG).

        Returns:
            Tuple: (negative log-likelihood, negative gradient, [optional: OPG])
        """

        N, J, K = X.shape  # Extract dimensions
        num_features = K
        thetas = betas[num_features:]  # Extract lambda coefficients (size: num_nests)
        lambdas = 1 / (1 + np.exp(-thetas))
        # Compute probabilities using all betas
        p = self.compute_probabilities(betas, X, avail)  # Shape: (N, J)

        # Compute log-likelihood
        chosen_probs = self.np.sum(y * p, axis=1)  # Select probabilities for chosen alternatives
        chosen_probs = self.np.clip(chosen_probs, 1e-10, None)  # Avoid log(0)
        loglik = self.np.sum(self.np.log(chosen_probs))  # Sum over all observations

        # Apply weights (if provided)
        if weights is not None:
            loglik = self.np.sum(weights[:, 0] * self.np.log(chosen_probs))  # Weighted log-likelihood

        # Initialize gradient computation
        grad = None
        opg = None  # Outer product of gradients
        if self.return_grad:

            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # grad_X for Nested Logit
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            V = self.np.einsum('njk,k->nj', X, betas[:num_features])  # Utilities V_ij
            grad_X = self.np.zeros((1, num_features))  # Initialize
            grad_X_obs = self.np.zeros((N, num_features))

            # Precompute nest utilities and their derivatives
            dV_nest = {}  # dV_g / dbeta_k for each nest g
            V_nest_vals = []  # To compute V_root later

            for nest_name, alt_indices in self.nests.items():
                lambda_val = lambdas[list(self.nests.keys()).index(nest_name)]
                V_sub = V[:, alt_indices] / lambda_val
                V_max = self.np.max(V_sub, axis=1, keepdims=True)  # Shape: (N, 1)
                V_max = self.np.where(self.np.isfinite(V_max), V_max, 0.0)
                exp_term = self.np.exp(V_sub - V_max)
                if avail is not None:
                    exp_term *= avail[:, alt_indices]

                sum_exp = self.np.sum(exp_term, axis=1, keepdims=True)
                sum_exp = self.np.where(sum_exp == 0, 1e-20, sum_exp)
                logS = V_max + self.np.log(sum_exp)
                P_nest = exp_term / sum_exp
                dV_nest[nest_name] = self.np.einsum('njk,nj->nk', X[:, alt_indices, :], P_nest)

                # Store V_g for root calculation
                V_g = lambda_val * logS
                V_nest_vals.append(V_g)

            # Compute V_root and dV_root/dbeta_k
            V_nest_vals = self.np.column_stack(V_nest_vals)  # Shape: (N, num_nests)
            V_nest_max = self.np.max(V_nest_vals, axis=1, keepdims=True)
            V_nest_max = self.np.where(self.np.isfinite(V_nest_max), V_nest_max, 0.0)
            exp_V_root = self.np.exp(V_nest_vals - V_nest_max)
            sum_exp_V_root = self.np.sum(exp_V_root, axis=1, keepdims=True)
            P_nest_root = exp_V_root / sum_exp_V_root  # P(g|root)

            dV_root_dbeta = self.np.zeros((N, num_features))

            for idx, nest_name in enumerate(self.nests.keys()):
                dV_root_dbeta += P_nest_root[:, idx:idx + 1] * dV_nest[nest_name]

            # For each individual, compute gradient for chosen alternative
            for i in range(N):
                chosen_alt = self.np.where(y[i, :] == 1)[0][0]
                chosen_nest = None
                for nest_name, alts in self.nests.items():
                    if chosen_alt in alts:
                        chosen_nest = nest_name
                        break

                if chosen_nest is None:
                    raise ValueError(f"Chosen alternative {chosen_alt} not found in any nest.")

                lambda_g = lambdas[list(self.nests.keys()).index(chosen_nest)]

                # Gradient ln P_ij respect to beta_k

                term1 = (X[i, chosen_alt, :] - dV_nest[chosen_nest][i]) / lambda_g
                term2 = dV_nest[chosen_nest][i] - dV_root_dbeta[i]
                dlogP_dbeta = term1 + term2
                w_i = float(weights[i, 0]) if weights is not None else 1.0

                grad_X += w_i * dlogP_dbeta
                grad_X_obs[i, :] = w_i * dlogP_dbeta

            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # grad_lambdas for Nested Logit
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            grad_lambdas = self.np.zeros(len(lambdas))
            grad_lambdas_obs = self.np.zeros((N, len(lambdas)))

            nest_names = list(self.nests.keys())
            G = len(nest_names)

            # Precompute per-nest quantities: P(k|g), sum_PV_g, logS_g, IV_g
            P_k_given = {}  # dict: nest_name -> (N, m_g) matrix
            sumPV_per_nest = {}  # dict: nest_name -> (N,) vector: sum_k P(k|g) * V_k
            logS_per_nest = {}  # dict: nest_name -> (N,) vector: log S_g
            IV = self.np.zeros((N, G))  # IV[i, g_idx] = lambda_g * logS_g[i]

            for idx, nest_name in enumerate(nest_names):
                alt_indices = self.nests[nest_name]
                lambda_val = float(lambdas[idx])
                V_sub = V[:, alt_indices] / lambda_val
                V_max = self.np.max(V_sub, axis=1, keepdims=True)  # Shape: (N, 1)
                exp_term = self.np.exp(V_sub - V_max)  # shape (N, m_g)
                if avail is not None:
                    exp_term = exp_term * avail[:, alt_indices]
                sum_exp = self.np.sum(exp_term, axis=1, keepdims=True)  # shape (N, 1)
                sum_exp = self.np.where(sum_exp == 0.0, 1e-20, sum_exp)
                logS = V_max.squeeze() + self.np.log(sum_exp[:, 0])
                P = exp_term / sum_exp  # shape (N, m_g)
                P_k_given[nest_name] = P

                sumPV = self.np.sum(P * V[:, alt_indices], axis=1)  # shape (N,)
                sumPV_per_nest[nest_name] = sumPV

                logS_per_nest[nest_name] = logS  # shape (N,)

                IV[:, idx] = lambda_val * logS

                max_IV = self.np.max(IV, axis=1, keepdims=True)  # (N,1)
                max_IV = self.np.where(self.np.isfinite(max_IV), max_IV, 0.0)

            # T per individual (sum of IVs across nests)
            T = self.np.sum(self.np.exp(IV - max_IV), axis=1, keepdims=True)  # shape (N,)
            T = self.np.where(T == 0.0, 1e-20, T)

            P_nests_matrix = self.np.exp(IV - max_IV) / T

            # Compute per-individual contributions
            for i in range(N):
                import pdb
                # pdb.set_trace()
                chosen_alt = self.np.where(y[i, :] == 1)[0][0]
                w_i = float(weights[i, 0]) if weights is not None else 1.0
                # Nest of chosen alternative
                chosen_nest_idx = None
                for idx, (name, alts) in enumerate(self.nests.items()):
                    if chosen_alt in alts:
                        chosen_nest_idx = idx
                        chosen_nest_name = name
                        break
                if chosen_nest_idx is None:
                    raise ValueError(f"Chosen alternative {chosen_alt} not found in any nest.")

                lambda_g = float(lambdas[chosen_nest_idx])
                V_j = float(V[i, chosen_alt])  # V_{A1}
                sumPV_g = float(sumPV_per_nest[chosen_nest_name][i])  # Σ_k P(k|A) V_k
                logS_g = float(logS_per_nest[chosen_nest_name][i])  # ln S_A
                T_i = float(T[i, 0])  # T has shape (N,1) due to keepdims=True

                # TERM 1: ( sumPV_g - V_j ) / lambda_g^2
                term1 = (sumPV_g - V_j) / (lambda_g ** 2)

                # TERM 2: (1 - P) * ( ln S_g - sumPV_g / lambda_g )
                P_m = P_nests_matrix[i, chosen_nest_idx]

                term2 = (1.0 - P_m) * (logS_g - sumPV_g / lambda_g)

                dlogP_dlambda = term1 + term2

                # Gradient contribution for chosen nest.  ``weights`` was
                # applied to the likelihood but not to the score; multiply it
                # here so the two remain the derivative of the same objective.
                grad_lambdas[chosen_nest_idx] += w_i * dlogP_dlambda
                grad_lambdas_obs[i, chosen_nest_idx] = w_i * dlogP_dlambda

                # Gradient contributrion for NON choosen Nest
                for h_idx, h_name in enumerate(nest_names):
                    if h_idx != chosen_nest_idx:
                        lambda_h = float(lambdas[h_idx])
                        logS_h = float(logS_per_nest[h_name][i])  # ln S_{ih}
                        sumPV_h = float(sumPV_per_nest[h_name][i])  # E_h[V] = sum_k P(k|h) * V_k
                        if lambda_h == 0:
                            print("HERE")

                            # pdb.set_trace()

                        P_h = P_nests_matrix[i, h_idx]  # P(i,h)
                        dlogh_dlambda = - P_h * (logS_h - (sumPV_h / lambda_h))
                        grad_lambdas[h_idx] += w_i * dlogh_dlambda
                        grad_lambdas_obs[i, h_idx] = w_i * dlogh_dlambda

            # The optimiser carries the logistic transform
            # lambda = 1/(1+exp(-theta)); the expressions above are
            # d log P / d lambda, so apply d lambda / d theta.
            jac = lambdas * (1.0 - lambdas)
            grad_lambdas = grad_lambdas * jac
            grad_lambdas_obs = grad_lambdas_obs * jac[self.np.newaxis, :]

            grad = self.np.concatenate([grad_X.reshape(-1), grad_lambdas])  # Shape: (K + num_nests)

            # Compute gradient per observation for OPG
            if return_opg:

                # pdb.set_trace()

                # Concatenate per-observation gradients
                gradients_per_obs = self.np.concatenate([grad_X_obs, grad_lambdas_obs], axis=1)  # Shape: (N, K + num_nests)

                # Compute Outer Product of Gradients
                self.gradients_per_obs = gradients_per_obs
                mean_g = gradients_per_obs.mean(axis=0, keepdims=True)  # shape (1,P)
                centered = gradients_per_obs - mean_g
                # opg = centered.T @ centered
                opg = gradients_per_obs.T @ gradients_per_obs  # Shape: (K + num_nests, K + num_nests)

        # Return negative log-likelihood, gradient, and optionally OPG
        if return_opg:

            return (-loglik, -grad, opg) if self.return_grad else (-loglik, opg)

        else:
            return (-loglik, -grad) if self.return_grad else (-loglik)

    def get_loglik_and_gradient_jax(self, betas, X, y, weights, avail, return_opg=False):
        N, J, K = X.shape
        num_features = K
        lambdas = betas[num_features:]

        # Ensure y is a JAX array
        y = self.np.array(y)

        # Compute probabilities
        p = self.compute_probabilities(betas, X, avail)  # Shape: (N, J)
        chosen_probs = self.np.sum(y * p, axis=1)  # Select probabilities for chosen alternatives
        chosen_probs = self.np.clip(chosen_probs, 1e-10, None)  # Avoid log(0)
        loglik = self.np.sum(self.np.log(chosen_probs))

        # Apply weights (if provided)
        if weights is not None:
            loglik = self.np.sum(weights[:, 0] * self.np.log(chosen_probs))

        if self._jax:
            return -loglik
        grad = None
        opg = None
        if self.return_grad:
            # Compute utilities
            V = self.np.einsum('njk,k->nj', X, betas[:num_features])  # Shape: (N, J)

            # Initialize gradients
            grad_X = self.np.zeros((1, num_features))  # Gradient with respect to betas (features)
            grad_X_obs = self.np.zeros((N, num_features))  # Per-observation gradient for betas
            grad_lambdas = self.np.zeros(len(self.nests))  # Gradient with respect to lambdas
            grad_lambdas_obs = self.np.zeros((N, len(self.nests)))  # Per-observation gradient for lambdas

            # Precompute nest utilities and their derivatives
            dV_nest = {}
            V_nest_vals = []
            nest_names = list(self.nests.keys())
            G = len(nest_names)

            for idx, (nest_name, alt_indices) in enumerate(self.nests.items()):
                lambda_val = lambdas[idx]
                V_sub = V[:, alt_indices] / lambda_val
                V_max = self.np.max(V_sub, axis=1, keepdims=True)
                V_max = self.np.where(self.np.isfinite(V_max), V_max, 0.0)
                exp_term = self.np.exp(V_sub - V_max)
                if avail is not None:
                    exp_term *= avail[:, alt_indices]

                sum_exp = self.np.sum(exp_term, axis=1, keepdims=True)
                sum_exp = self.np.where(sum_exp == 0, 1e-20, sum_exp)
                logS = V_max + self.np.log(sum_exp)
                P_nest = exp_term / sum_exp
                dV_nest[nest_name] = self.np.einsum('njk,nj->nk', X[:, alt_indices, :], P_nest)

                V_g = lambda_val * logS
                V_nest_vals.append(V_g)

            V_nest_vals = self.np.column_stack(V_nest_vals)
            V_nest_max = self.np.max(V_nest_vals, axis=1, keepdims=True)
            V_nest_max = self.np.where(self.np.isfinite(V_nest_max), V_nest_max, 0.0)
            exp_V_root = self.np.exp(V_nest_vals - V_nest_max)
            sum_exp_V_root = self.np.sum(exp_V_root, axis=1, keepdims=True)
            P_nest_root = exp_V_root / sum_exp_V_root

            dV_root_dbeta = self.np.zeros((N, num_features))
            for idx, nest_name in enumerate(nest_names):
                dV_root_dbeta += P_nest_root[:, idx:idx + 1] * dV_nest[nest_name]

            def compute_individual_gradient(i, carry):
                grad_X, grad_X_obs, grad_lambdas, grad_lambdas_obs = carry

                # Find the chosen alternative
                chosen_alt = self.np.argmax(y[i, :])  # Index of the chosen alternative

                # Convert `self.nests` into a JAX-compatible structure
                nested_alternatives = self.np.array([self.np.array(alts) for alts in self.nests.values()])

                # Find the chosen nest index
                def is_in_nest(nest_alternatives):
                    return self.np.any(nest_alternatives == chosen_alt)

                chosen_nest_mask = self.vmap(is_in_nest)(nested_alternatives)  # Apply to all nests
                chosen_nest_idx = self.np.argmax(chosen_nest_mask)  # Get the index of the chosen nest

                # Convert dV_nest into a JAX array
                # Shape: (num_nests, N, num_features)
                dV_nest_array = self.np.stack([dV_nest[nest_name] for nest_name in nest_names])

                # Use `jax.lax.dynamic_index_in_dim` for dynamic indexing
                chosen_alt_features = self.lax.dynamic_index_in_dim(X, chosen_alt, axis=1, keepdims=False)[i, :]
                dV_nest_chosen = self.lax.dynamic_index_in_dim(dV_nest_array, chosen_nest_idx, axis=0, keepdims=False)[
                    i, :]

                # Compute gradients
                lambda_g = lambdas[chosen_nest_idx]
                term1 = (chosen_alt_features - dV_nest_chosen) / lambda_g
                term2 = dV_nest_chosen - dV_root_dbeta[i]
                dlogP_dbeta = term1 + term2

                grad_X = grad_X + dlogP_dbeta
                grad_X_obs = grad_X_obs.at[i, :].set(dlogP_dbeta)

                # Gradient with respect to lambda
                V_j = self.lax.dynamic_index_in_dim(V, chosen_alt, axis=1, keepdims=False)[i]
                sumPV_g = self.np.sum(P_nest_root[i, chosen_nest_idx] * V[i, :])
                logS_g = self.np.log(self.np.sum(self.np.exp(V[i, :] / lambda_g)))
                term1_lambda = (sumPV_g - V_j) / (lambda_g ** 2)
                term2_lambda = (1.0 - P_nest_root[i, chosen_nest_idx]) * (logS_g - sumPV_g / lambda_g)
                dlogP_dlambda = term1_lambda + term2_lambda

                grad_lambdas = grad_lambdas.at[chosen_nest_idx].add(dlogP_dlambda)
                grad_lambdas_obs = grad_lambdas_obs.at[i, chosen_nest_idx].set(dlogP_dlambda)

                return grad_X, grad_X_obs, grad_lambdas, grad_lambdas_obs

            # Use JAX's fori_loop for gradient computation
            grad_X, grad_X_obs, grad_lambdas, grad_lambdas_obs = self.lax.fori_loop(
                0, N, compute_individual_gradient, (grad_X, grad_X_obs, grad_lambdas, grad_lambdas_obs)
            )

            # Combine gradients
            grad = self.np.concatenate([grad_X.reshape(-1), grad_lambdas])

            if return_opg:
                gradients_per_obs = self.np.concatenate([grad_X_obs, grad_lambdas_obs], axis=1)
                mean_g = gradients_per_obs.mean(axis=0, keepdims=True)
                centered = gradients_per_obs - mean_g
                opg = centered.T @ centered

        # Return log-likelihood, gradients, and optional OPG
        if return_opg:
            return (-loglik, -grad, opg) if self.return_grad else (-loglik, opg)
        else:
            return (-loglik, -grad) if self.return_grad else (-loglik)

    def loglik_fn(self, betas, X, y, weights, avail):
        """
        Compute the negative log-likelihood as a scalar.
        """
        num_features = X.shape[2]
        lambdas = betas[num_features:]

        # Compute probabilities
        p = self.compute_probabilities(betas, X, avail)  # Shape: (N, J)
        chosen_probs = self.np.sum(y * p, axis=1)
        chosen_probs = self.np.clip(chosen_probs, 1e-10, None)  # Avoid log(0)

        # Compute log-likelihood
        loglik = self.np.log(chosen_probs)
        if weights is not None:
            loglik = weights[:, 0] * loglik
        return -self.np.sum(loglik)  # Return negative log-likelihood


    def optimize(self, betas_init, X, y, weights=None, avail=None, method="BFGS"):
        """
        Minimize the negative log-likelihood using jax.scipy.optimize.minimize.

        Args:
            betas_init (array): Initial guess for parameters.
            X (array): Feature matrix of shape (N, J, K).
            y (array): One-hot encoded choices of shape (N, J).
            weights (array or None): Optional weights for observations.
            avail (array or None): Availability of alternatives.
            method (str): Optimization method (default: "BFGS").

        Returns:
            result: Optimization result from jax.scipy.optimize.minimize.
        """
        # Partial function for the objective
        objective = lambda betas: self.loglik_fn(betas, X, y, weights, avail)

        # Compute gradients using JAX's autodiff
        '''
        #removing
        grad_fn = self.jaxgrad(objective)
        with timer('Trad solver'):
            # Use JAX's minimize function
            result = self.minimize(
                fun=objective,  # Objective function
                x0=betas_init,  # Initial guess
                jac=grad_fn,  # Gradient function
                method=method  # Optimization method
            )
        '''

        with timer('Jax Solver'):
            solver = self.jaxoptmin(fun=objective,  # Objective function


                method=method) # Optimization metho)
            opt_step= solver.run(betas_init)
            params, info = opt_step.params, opt_step.state
            result = Dict({
                "x": params,
                "fun": info.fun_val,
                "hess_inv": info.hess_inv,
                "nit": int(info.iter_num),
                "nfev": int(info.num_fun_eval),
                "njev": int(info.num_jac_eval),
                "status": int(info.status),
                "success": bool(info.success),
            })






        return result



    def compute_hessian_opg(self, betas, X, y, weights, avail):
        """
        Approximate the Hessian using the Outer Product of Gradients (OPG).

        Parameters:
            Same as compute_gradient.

        Returns:
            self.np.ndarray:
                Approximate Hessian matrix (K + num_nests, K + num_nests).
        """
        _, _, opg = self.get_loglik_and_gradient(betas, X, y, weights, avail, return_opg=True)
        return opg

    def compute_gradient_opg(self, betas, X, y, weights, avail):
        """
        Approximate the Hessian using the Outer Product of Gradients (OPG).

        Parameters:
            Same as compute_gradient.

        Returns:
            self.np.ndarray:
                Approximate Hessian matrix (K + num_nests, K + num_nests).
        """
        _, grad, opg = self.get_loglik_and_gradient(betas, X, y, weights, avail, return_opg=True)
        return grad

    def compute_log_lik(self, betas, X, y, weights, avail):
        _, grad, opg = self.get_loglik_and_gradient(betas, X, y, weights, avail, return_opg=True)
        return _



    


class MultiLayerNestedLogit(MultinomialLogit):
    """Multi-layer nested logit for a flat or hierarchical alternative tree.

    A nest node may contain ``alternatives`` and/or ``sub_nests`` (or be a
    plain sequence of alternative indices).  Lambdas are positive scale
    parameters estimated directly; probabilities and their analytic score are
    evaluated by recursive inclusive-value softmaxes.  Every alternative must
    belong to exactly one nest.  Recovery, likelihood and gradient checks live
    in ``tests/test_nested_and_gse_fits.py``.
    """
    __status__ = "BETA"
    # On the class, not the instance: a module attribute blocks pickling.
    np = np
    verbose = False

    def __init__(self, _jax=None):
        super(MultiLayerNestedLogit, self).__init__(_jax)
        self.descr = "Multi-Layer Nested Logit"
        self._pure_mnl_information_criteria = True
        self._tree = []
        self.nest_list = []
        self.nest_names = []
        self.lambdas_mapping = {}
        self._base_n_params = 0
        self._lambda_lower = 1e-4
        self._lambda_upper = 10.0

    @classmethod
    def v_print(cls, message):
        if cls.verbose:
            print(message)

    def _assign_lambda_indices(self, nests, index=0, nest_list=None):
        """Recursively assign one lambda index to each nest node."""
        if nest_list is None:
            nest_list = []
        for nest_name, nest in nests.items():
            self.lambdas_mapping[nest_name] = index
            nest_list.append(nest_name)
            index += 1
            if isinstance(nest, dict) and "sub_nests" in nest:
                index, nest_list = self._assign_lambda_indices(
                    nest["sub_nests"], index, nest_list)
        return index, nest_list

    def fit(self, **kwargs):
        from time import time as _time
        from scipy.optimize import minimize

        self.fit_start_time = _time()
        self.Hinv = None
        fit_X = kwargs.get('X', self.X)
        fit_y = kwargs.get('y', self.y)
        start = np.asarray(kwargs.get('betas', self.betas), dtype=float).ravel()
        expected = self._base_n_params + self.num_nests
        if start.size != expected:
            raise ValueError(
                f"expected {expected} parameters, got {start.size}")
        bounds = list(self.bounds) if self.bounds is not None else None
        if bounds is not None and len(bounds) != start.size:
            raise ValueError(
                f"bounds length {len(bounds)} does not match {start.size} parameters")

        def _objective(params):
            loglik, grad_loglik = self._loglik_and_gradient_full(
                params, fit_X, fit_y, self.weights, self.avail)
            return -float(loglik), -np.asarray(grad_loglik, dtype=float)

        result = minimize(
            _objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
            options={
                "maxiter": int(self.maxiter),
                "ftol": float(self.ftol),
                "gtol": float(self.gtol),
                "disp": False,
            },
        )
        fit_betas = np.asarray(result.x, dtype=float)
        try:
            result['x'] = fit_betas
        except Exception:
            result.x = fit_betas

        # Accept a point whose score is stationary even if L-BFGS-B reports a
        # line-search or iteration limit.
        _, grad_nll = _objective(fit_betas)
        if not bool(getattr(result, 'success', False)):
            grad_norm = (float(np.max(np.abs(grad_nll)))
                         if np.size(grad_nll) else 0.0)
            if np.isfinite(grad_norm) and grad_norm <= max(float(self.gtol), 1e-5):
                try:
                    result['success'] = True
                    result.success = True
                except Exception:
                    pass

        hess_inv, covariance_status, covariance_message = (
            None, "not_requested", "")
        if self.return_hess:
            hess_inv, covariance_status, covariance_message = (
                self._observed_covariance(
                    fit_betas, fit_X, fit_y, self.weights, self.avail))
        self.Hinv = hess_inv
        self.covariance_status = covariance_status
        self.covariance_message = covariance_message
        self.covariance_matrix = hess_inv
        try:
            result['hess_inv'] = hess_inv
            result['covariance_status'] = covariance_status
            result['covariance_message'] = covariance_message
        except Exception:
            pass

        p = np.asarray(
            self.compute_probabilities(fit_betas, fit_X, self.avail),
            dtype=float)
        self.ind_pred_prob = p
        self.choice_pred_prob = p
        self.pred_prob = np.mean(p, axis=0)
        sample_size = int(fit_X.shape[0])
        if (getattr(self, 'coeff_names', None) is not None
                and len(self.coeff_names) == fit_betas.size):
            coeff_names = [str(name) for name in self.coeff_names]
        else:
            coeff_names = ([str(name) for name in np.asarray(self.Xnames).ravel()]
                           + [f"lambda_{name}" for name in self.nest_list])
        self.post_process(result, coeff_names, sample_size)
        self.betas = fit_betas.copy()
        self.lambdas = fit_betas[self._base_n_params:].copy()
        self.result = result
        self.covariance_status = covariance_status
        self.covariance_message = covariance_message
        return result


    def setup(self, X, y, varnames=None, isvars=None, alts=None, ids=None,
              nests=None, lambdas=None, lambdas_mapping=None,
              fit_intercept=False, **kwargs):
        """Set up a multi-layer nested logit tree."""
        filtered_kwargs = {
            key: value for key, value in kwargs.items()
            if key not in ('lambdas_mapping',)
        }
        super().setup(
            X, y, varnames=varnames, isvars=isvars, alts=alts, ids=ids,
            fit_intercept=fit_intercept, **filtered_kwargs)
        if not nests or not isinstance(nests, dict):
            raise ValueError(
                "`nests` must be a nested dictionary representing the hierarchy of alternatives.")
        self.nests = nests
        self.lambdas_mapping = {}
        self.nest_list = []
        self._tree = self._parse_nest_tree(nests)
        self.nest_names = list(self.nest_list)
        self.num_nests = len(self.nest_list)

        seen = []

        def _collect(node):
            for child in node["children"]:
                if child["kind"] == "alt":
                    seen.append(child["alt"])
                else:
                    _collect(child["node"])

        for node in self._tree:
            _collect(node)
        if len(seen) != len(set(seen)):
            raise ValueError(
                "each alternative must appear in exactly one nest")
        expected_alts = set(range(int(self.J)))
        if set(seen) != expected_alts:
            missing = sorted(expected_alts - set(seen))
            raise ValueError(
                "every alternative must belong to exactly one nest; "
                f"missing {missing}")

        if lambdas is None:
            lambda_vec = np.ones(self.num_nests, dtype=float)
        elif isinstance(lambdas, dict):
            lambda_vec = np.array(
                [float(lambdas.get(name, 1.0)) for name in self.nest_list],
                dtype=float)
        else:
            lambda_vec = np.asarray(lambdas, dtype=float).ravel()
            if lambda_vec.size != self.num_nests:
                raise ValueError(
                    f"lambdas has {lambda_vec.size} values but the nest "
                    f"tree has {self.num_nests} nests")
            lambda_vec = lambda_vec.copy()
        if (np.any(~np.isfinite(lambda_vec))
                or np.any(lambda_vec <= 0.0)):
            raise ValueError("nest lambdas must be positive finite values")

        self._base_n_params = int(len(self.betas))
        self.betas = np.concatenate([
            np.asarray(self.betas, dtype=float), lambda_vec])
        self.lambdas = lambda_vec.copy()
        self.num_features = int(self.Kf + self.Kftrans)
        base_names = [str(name) for name in np.asarray(self.Xnames).ravel()]
        if len(base_names) < self._base_n_params:
            base_names += [f"beta_{i}" for i in range(
                len(base_names), self._base_n_params)]
        elif len(base_names) > self._base_n_params:
            base_names = base_names[:self._base_n_params]
        self.coeff_names = base_names + [
            f"lambda_{name}" for name in self.nest_list]
        self.method = "L-BFGS-B"
        self.bounds = (
            [(None, None)] * self._base_n_params
            + [(self._lambda_lower, self._lambda_upper)] * self.num_nests)
        return self

    def _parse_nest_tree(self, nests):
        """Normalize flat or multi-level nest definitions into tree nodes."""
        n_alts = int(self.J)

        def _alt_index(value):
            try:
                idx = int(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"invalid alternative {value!r} in nests") from None
            if idx < 0 or idx >= n_alts:
                raise ValueError(
                    f"alternative index {idx} out of range 0..{n_alts - 1}")
            return idx

        def _parse_node(name, node):
            name = str(name)
            if name in self.lambdas_mapping:
                raise ValueError(f"duplicate nest name {name!r}")
            lambda_index = len(self.nest_list)
            self.lambdas_mapping[name] = lambda_index
            self.nest_list.append(name)
            children = []
            if isinstance(node, dict):
                if ("alternatives" in node
                        and node["alternatives"] is not None):
                    alts_node = node["alternatives"]
                    if isinstance(alts_node, dict):
                        alts_node = list(alts_node.keys())
                    if isinstance(alts_node, (str, bytes)):
                        raise ValueError(
                            f"nest {name!r} alternatives must be a sequence")
                    for alt in alts_node:
                        children.append(
                            {"kind": "alt", "alt": _alt_index(alt)})
                if ("sub_nests" in node
                        and node["sub_nests"] is not None):
                    sub = node["sub_nests"]
                    if not isinstance(sub, dict) or not sub:
                        raise ValueError(
                            f"nest {name!r} sub_nests must be a non-empty dict")
                    for child_name, child_node in sub.items():
                        children.append({
                            "kind": "node",
                            "node": _parse_node(child_name, child_node),
                        })
                if not children and node:
                    # Also accept a plain mapping of child nest names to
                    # child definitions without the sub_nests wrapper.
                    for child_name, child_node in node.items():
                        children.append({
                            "kind": "node",
                            "node": _parse_node(child_name, child_node),
                        })
            elif isinstance(node, (list, tuple, set, np.ndarray)):
                alts_node = list(node)
                if not alts_node:
                    raise ValueError(f"nest {name!r} is empty")
                for alt in alts_node:
                    children.append(
                        {"kind": "alt", "alt": _alt_index(alt)})
            else:
                raise ValueError(
                    f"invalid nest definition for {name!r}: expected a mapping or sequence")
            if not children:
                raise ValueError(f"nest {name!r} is empty")
            alt_to_child = np.full(n_alts, -1, dtype=int)
            all_alts = []
            for c, child in enumerate(children):
                if child["kind"] == "alt":
                    alt = child["alt"]
                    if alt_to_child[alt] != -1:
                        raise ValueError(
                            f"alternative {alt} appears more than once in nest {name!r}")
                    alt_to_child[alt] = c
                    all_alts.append(alt)
                else:
                    for alt in child["node"]["all_alts"]:
                        if alt_to_child[alt] != -1:
                            raise ValueError(
                                f"alternative {alt} appears more than once in nest {name!r}")
                        alt_to_child[alt] = c
                        all_alts.append(alt)
            return {
                "name": name,
                "lambda_index": lambda_index,
                "children": children,
                "all_alts": all_alts,
                "alt_to_child": alt_to_child,
            }

        tree = [_parse_node(name, node) for name, node in nests.items()]
        if not tree:
            raise ValueError("`nests` must contain at least one nest")
        return tree

    def _initialize_lambdas(self, nests):
        """Recursively initialize lambda values for all nests."""
        for key, value in nests.items():
            if key not in self.lambdas:
                self.lambdas[key] = 1.0  # Default lambda value
            if isinstance(value, dict):
                self._initialize_lambdas(value)

    def _flatten_nests(self, nests):
        """
        Recursively flatten the nested dictionary to extract all nest names.
        """
        nest_list = []
        for key, value in nests.items():
            nest_list.append(key)
            if isinstance(value, dict):
                nest_list.extend(self._flatten_nests(value))
        return nest_list

    @staticmethod
    def _softmax_rows(values):
        """Row-wise softmax and log-sum-exp; all-unavailable rows give zeros."""
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(values)
        row_max = np.max(np.where(finite, values, -np.inf), axis=1)
        has_value = np.isfinite(row_max)
        safe_max = np.where(has_value, row_max, 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            exp_values = np.where(
                finite, np.exp(values - safe_max[:, None]), 0.0)
        denom = np.sum(exp_values, axis=1)
        probs = np.divide(
            exp_values, denom[:, None], out=np.zeros_like(exp_values),
            where=denom[:, None] > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            logsum = np.where(
                has_value,
                safe_max + np.log(np.maximum(denom, 1e-300)),
                -np.inf,
            )
        return probs, logsum

    def _utilities(self, base_betas, X):
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 3:
            raise ValueError(f"X must be 3D (N, J, K). Got shape: {X_arr.shape}")
        base_betas = np.asarray(base_betas, dtype=float).ravel()
        utilities = np.zeros(X_arr.shape[:2], dtype=float)
        if self.Kf > 0:
            fxidx = np.asarray(self.fxidx, dtype=bool)
            X_fixed = X_arr[:, :, fxidx]
            utilities = np.einsum("njk,k->nj", X_fixed, base_betas[:self.Kf])
        if self.Kftrans > 0:
            fxtransidx = np.asarray(self.fxtransidx, dtype=bool)
            X_trans = X_arr[:, :, fxtransidx]
            trans_lambdas = base_betas[
                self.Kf + self.Kftrans:self.Kf + 2 * self.Kftrans]
            X_transformed = self.trans_func(X_trans, trans_lambdas)
            utilities = utilities + np.einsum(
                "njk,k->nj", X_transformed,
                base_betas[self.Kf:self.Kf + self.Kftrans])
        return utilities

    def _forward_tree(self, betas, X, avail=None):
        betas = np.asarray(betas, dtype=float).ravel()
        expected = self._base_n_params + self.num_nests
        if betas.size != expected:
            raise ValueError(
                f"expected {expected} parameters, got {betas.size}")
        base_betas = betas[:self._base_n_params]
        lambdas = betas[self._base_n_params:]
        if np.any(~np.isfinite(lambdas)) or np.any(lambdas <= 0.0):
            raise ValueError("nest lambdas must be positive finite values")
        utilities = self._utilities(base_betas, X)
        n_cases, n_alts = utilities.shape
        if n_alts != int(self.J):
            raise ValueError(
                f"X has {n_alts} alternatives; model has {self.J}")
        avail_mask = None
        if avail is not None:
            avail_arr = np.asarray(avail)
            if avail_arr.size:
                if avail_arr.ndim == 1 and avail_arr.size == n_cases * n_alts:
                    avail_arr = avail_arr.reshape(n_cases, n_alts)
                avail_arr = np.asarray(avail_arr, dtype=float)
                if avail_arr.shape != (n_cases, n_alts):
                    raise ValueError(
                        f"avail must have shape ({n_cases}, {n_alts})")
                avail_mask = avail_arr > 0.0
        if not self._tree:
            raise RuntimeError(
                "MultiLayerNestedLogit must be set up before computing probabilities")

        def _forward_node(node):
            lam = float(lambdas[node["lambda_index"]])
            children = node["children"]
            child_values = np.empty((n_cases, len(children)), dtype=float)
            child_runtimes = []
            child_probs = []
            for c, child in enumerate(children):
                if child["kind"] == "alt":
                    alt = child["alt"]
                    value = utilities[:, alt].copy()
                    if avail_mask is not None:
                        value = np.where(avail_mask[:, alt], value, -np.inf)
                    child_values[:, c] = value
                    p_full = np.zeros((n_cases, n_alts), dtype=float)
                    p_full[:, alt] = 1.0
                    child_probs.append(p_full)
                    child_runtimes.append(None)
                else:
                    rt = _forward_node(child["node"])
                    child_values[:, c] = rt["W"]
                    child_probs.append(rt["P_full"])
                    child_runtimes.append(rt)
            z = child_values / lam
            p_child, log_z = self._softmax_rows(z)
            w_node = lam * log_z
            p_full = np.zeros((n_cases, n_alts), dtype=float)
            for c, child in enumerate(children):
                if child["kind"] == "alt":
                    p_full[:, child["alt"]] += p_child[:, c]
                else:
                    p_full += p_child[:, c, None] * child_probs[c]
            return {
                "lambda": lam,
                "lambda_index": node["lambda_index"],
                "children": children,
                "child_rts": child_runtimes,
                "child_values": child_values,
                "p_child": p_child,
                "logZ": log_z,
                "W": w_node,
                "P_full": p_full,
                "alt_to_child": node["alt_to_child"],
            }

        top_runtimes = [_forward_node(node) for node in self._tree]
        w_top = np.column_stack([rt["W"] for rt in top_runtimes])
        p_top, log_z_top = self._softmax_rows(w_top)
        probs = np.zeros((n_cases, n_alts), dtype=float)
        for i, rt in enumerate(top_runtimes):
            probs += p_top[:, i, None] * rt["P_full"]
        return utilities, probs, top_runtimes, p_top, log_z_top, lambdas

    def compute_probabilities(self, betas, X, avail=None, return_logsum=False):
        """Compute hierarchical nested-logit probabilities, shape ``(N, J)``."""
        _, probs, _, _, log_z_top, _ = self._forward_tree(betas, X, avail)
        if return_logsum:
            return probs, log_z_top
        return probs

    def _loglik_and_gradient_full(self, betas, X, y, weights=None, avail=None):
        betas = np.asarray(betas, dtype=float).ravel()
        utilities, probs, top_runtimes, p_top, _, _ = (
            self._forward_tree(betas, X, avail))
        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(utilities.shape[0], int(self.J))
        n_cases, n_alts = y_arr.shape
        if n_cases != utilities.shape[0] or n_alts != utilities.shape[1]:
            raise ValueError("y shape does not match X choice situations")
        if weights is not None:
            w_arr = np.asarray(weights, dtype=float)
            if w_arr.ndim > 1:
                w_arr = w_arr[:, 0]
            if w_arr.size != n_cases:
                raise ValueError(f"weights must have {n_cases} entries")
            case_w = w_arr
        else:
            case_w = np.ones(n_cases, dtype=float)
        chosen_prob = np.clip(np.sum(y_arr * probs, axis=1), 1e-300, None)
        loglik = float(np.sum(case_w * np.log(chosen_prob)))

        if self.Kftrans > 0:
            grad_loglik = self._numerical_gradient_loglik(
                betas, X, y_arr, case_w, avail)
            return loglik, grad_loglik

        chosen = np.argmax(y_arr, axis=1)
        root_map = np.full(int(self.J), -1, dtype=int)
        for i, node in enumerate(self._tree):
            for alt in node["all_alts"]:
                root_map[alt] = i
        chosen_top = root_map[chosen]
        top_count = len(top_runtimes)
        selected_top = np.zeros((n_cases, top_count), dtype=float)
        valid_top = chosen_top >= 0
        selected_top[np.arange(n_cases)[valid_top], chosen_top[valid_top]] = 1.0
        alpha_top = selected_top - p_top
        score_v = np.zeros((n_cases, int(self.J)), dtype=float)
        score_lambda = np.zeros((n_cases, self.num_nests), dtype=float)

        def _backward(rt, alpha):
            lam = rt["lambda"]
            p_child = rt["p_child"]
            child_values = rt["child_values"]
            children = rt["children"]
            alt_to_child = rt["alt_to_child"]
            safe_chosen = np.clip(chosen, 0, int(self.J) - 1)
            child_index = alt_to_child[safe_chosen].astype(int).copy()
            contains = child_index >= 0
            n_children = len(children)
            selected = np.zeros((n_cases, n_children), dtype=float)
            if np.any(contains):
                selected[np.arange(n_cases)[contains],
                         child_index[contains]] = 1.0
            finite_child = np.isfinite(child_values)
            safe_values = np.where(finite_child, child_values, 0.0)
            expected_child = np.sum(p_child * safe_values, axis=1)
            selected_value = np.sum(selected * safe_values, axis=1)
            own = np.where(
                contains,
                (expected_child - selected_value) / (lam * lam),
                0.0,
            )
            log_z = rt["logZ"]
            dW_dlam = np.where(
                np.isfinite(log_z), log_z - expected_child / lam, 0.0)
            score_lambda[:, rt["lambda_index"]] += own + alpha * dW_dlam
            alpha_child = alpha[:, None] * p_child
            if np.any(contains):
                alpha_child = alpha_child + np.where(
                    contains[:, None], (selected - p_child) / lam, 0.0)
            for c, child in enumerate(children):
                if child["kind"] == "alt":
                    score_v[:, child["alt"]] += alpha_child[:, c]
                else:
                    _backward(rt["child_rts"][c], alpha_child[:, c])

        for i, rt in enumerate(top_runtimes):
            _backward(rt, alpha_top[:, i])

        weighted_score_v = score_v * case_w[:, None]
        X_arr = np.asarray(X, dtype=float)
        X_fixed = X_arr[:, :, np.asarray(self.fxidx, dtype=bool)]
        grad_base = np.einsum("nj,njk->k", weighted_score_v, X_fixed)
        if grad_base.size != self._base_n_params:
            if grad_base.size < self._base_n_params:
                grad_base = np.concatenate([
                    grad_base,
                    np.zeros(self._base_n_params - grad_base.size),
                ])
            else:
                grad_base = grad_base[:self._base_n_params]
        grad_lambda = np.sum(score_lambda * case_w[:, None], axis=0)
        return loglik, np.concatenate([grad_base, grad_lambda])

    def _loglik_only(self, betas, X, y_arr, case_w, avail):
        _, probs, *_ = self._forward_tree(betas, X, avail)
        chosen_prob = np.clip(np.sum(y_arr * probs, axis=1), 1e-300, None)
        return float(np.sum(case_w * np.log(chosen_prob)))

    def _numerical_gradient_loglik(self, betas, X, y_arr, case_w, avail,
                                   eps=1e-6):
        betas = np.asarray(betas, dtype=float).ravel()
        grad = np.zeros_like(betas)
        for i in range(betas.size):
            step = eps * max(1.0, abs(float(betas[i])))
            if i >= self._base_n_params:
                step = min(step, 0.25 * max(float(betas[i]), self._lambda_lower))
            up = betas.copy()
            down = betas.copy()
            up[i] += step
            down[i] -= step
            grad[i] = (
                self._loglik_only(up, X, y_arr, case_w, avail)
                - self._loglik_only(down, X, y_arr, case_w, avail)
            ) / (2.0 * step)
        return grad

    def get_loglik_and_gradient(self, betas, X, y, weights, avail):
        loglik, grad_loglik = self._loglik_and_gradient_full(
            np.asarray(betas, dtype=float), X, y, weights, avail)
        if getattr(self, "return_grad", True):
            return (-float(loglik), -np.asarray(grad_loglik, dtype=float))
        return (-float(loglik),)

    def _observed_covariance(self, betas, X, y, weights, avail, eps=1e-4):
        betas = np.asarray(betas, dtype=float).ravel()
        n_params = betas.size
        steps = np.array(
            [eps * max(1.0, abs(float(v))) for v in betas], dtype=float)
        for i in range(self._base_n_params, n_params):
            if betas[i] - steps[i] <= 0.0:
                steps[i] = 0.25 * max(float(betas[i]), self._lambda_lower)

        def score_nll(vector):
            _, grad_loglik = self._loglik_and_gradient_full(
                np.asarray(vector, dtype=float), X, y, weights, avail)
            return -np.asarray(grad_loglik, dtype=float)

        hess = np.empty((n_params, n_params), dtype=float)
        for i in range(n_params):
            step = np.zeros(n_params, dtype=float)
            step[i] = steps[i]
            hess[:, i] = (
                score_nll(betas + step) - score_nll(betas - step)
            ) / (2.0 * steps[i])
        hess = (hess + hess.T) / 2.0
        try:
            return self._invert_information(hess), "observed", ""
        except Exception as exc:
            eigvals, eigvecs = np.linalg.eigh(hess)
            cutoff = max(float(np.max(eigvals)), 0.0) * 1e-8 \
                if eigvals.size else 0.0
            keep = eigvals > cutoff
            if not np.any(keep):
                return None, "failed", f"Observed information matrix unusable: {exc}"
            cov = (eigvecs[:, keep] / eigvals[keep]) @ eigvecs[:, keep].T
            cov = (cov + cov.T) / 2.0
            status = f"observed-rank-deficient({int(keep.sum())}/{n_params})"
            return cov, status, f"Rank-deficient observed information matrix: {exc}"

    def predict_proba(self, X=None, avail=None):
        if getattr(self, "coeff_est", None) is None:
            raise RuntimeError(
                "MultiLayerNestedLogit must be fit before prediction")
        if X is None:
            if avail is None and hasattr(self, "ind_pred_prob"):
                return np.asarray(self.ind_pred_prob, dtype=float)
            X = self.X
        if avail is None and X is self.X:
            avail = self.avail
        return np.asarray(
            self.compute_probabilities(self.coeff_est, X, avail), dtype=float)

    def apply_combined_transformation(self, X, lambdas):
        """
        Apply transformations to all variables in X.
        Fixed variables remain unchanged, while transformed variables
        undergo the Box-Cox transformation.
        """
        # Preallocate transformed matrix
        X_transformed = self.np.zeros_like(X)

        # Determine which variables to transform
        fixed_idx = ~self.fxtransidx  # Indices of fixed variables
        trans_idx = self.fxtransidx  # Indices of transformed variables

        # Fixed variables: No transformation
        X_transformed[:, :, fixed_idx] = X[:, :, fixed_idx]

        # Transformed variables: Apply Box-Cox transformation
        with self.np.errstate(divide='ignore', invalid='ignore'):  # Suppress warnings for log(0)
            X_transformed[:, :, trans_idx] = self.np.where(
                lambdas == 0,
                self.np.log(X[:, :, trans_idx] + 1e-6),  # Log transform for lambda = 0
                ((X[:, :, trans_idx] ** lambdas) - 1) / lambdas  # Box-Cox for lambda != 0
            )

        return X_transformed

    def summarise(self, file=None):
        """Summarize the model results, including multi-layer nests."""
        return super().summarise(file=file)


class CrossNestedLogit(MultinomialLogit):
    """
    Cross-Nested Logit Model (inherits from MultinomialLogit).

    An alternative may belong to several nests.  With membership shares
    ``a[j, m]`` that sum to one over the nests of ``j``, and one scale
    ``mu[m] >= 1`` per nest (named ``lambda_<nest>``), the probabilities are

        P(j | m) = (a[j,m] e^V[j])^mu[m] / S[m],   S[m] = sum_j (a[j,m] e^V[j])^mu[m]
        P(m)     = S[m]^(1/mu[m]) / sum_l S[l]^(1/mu[l])
        P(j)     = sum_m P(m) P(j | m)

    ``mu = 1`` in every nest gives the multinomial logit, and disjoint nests
    give the nested logit with ``mu = 1 / lambda``.  Note the direction: a
    *larger* scale means closer substitutes, unlike ``NestedLogit``'s lambda.

    One ``alpha`` is shared by every alternative that sits in more than one
    nest: its share in the first nest listed is ``alpha``, and the nests after
    that split ``1 - alpha`` equally.

    Parameters are ordered [MNL parameters | one scale per nest | alpha].
    """

    # Its own evidence: tests/test_numerical_validation.py, and a comparison
    # with Larch in tests/test_larch_recovery.py.
    __status__ = "STABLE"
    # On the class, not the instance: a module attribute blocks pickling.
    np = np

    def __init__(self, _jax=None):
        super(CrossNestedLogit, self).__init__(_jax)
        self.descr = "Cross-Nested Logit"
        # ``fit`` reports the likelihood itself, without search penalties.
        self._pure_mnl_information_criteria = True
        self.nests = None  # Nest definitions
        self.lambda_mapping = {}  # Position of each nest's scale in ``betas``
        self.alpha_index = None  # Position of the shared alpha in ``betas``

    def setup(self, X, y, varnames=None, alts=None, ids=None, nests=None, fit_intercept=False, **kwargs):
        # Starting betas are a draw: take the caller's seed when it has one so a
        # search's ``random_state`` pins them too (issue #5).
        _seed = kwargs.pop("random_state", None)
        _seed = (int(_seed) if isinstance(_seed, (int, np.integer))
                 and not isinstance(_seed, bool) else 0)
        super().setup(X, y, varnames=varnames, alts=alts, ids=ids, fit_intercept=fit_intercept, **kwargs)
        # The scales and alpha are bounded.  This method also keeps the fit on
        # this class's own likelihood: the others hand it to the inherited JAX
        # ``optimize``, whose objective is the plain multinomial logit.
        self.method = 'L-BFGS-B'
        if not nests or not isinstance(nests, dict):
            raise ValueError("`nests` must be a dictionary representing the nest structure.")

        self.nests = nests
        member = np.zeros((self.J, len(nests)), dtype=bool)
        for m, (name, nest) in enumerate(nests.items()):
            for alt in (nest["alternatives"] if isinstance(nest, dict) else nest):
                if not 0 <= int(alt) < self.J:
                    raise ValueError(f"nest {name!r}: alternative index {alt} "
                                     f"is out of range 0..{self.J - 1}")
                member[int(alt), m] = True
        outside = np.flatnonzero(~member.any(axis=1))
        if outside.size:
            raise ValueError("every alternative must belong to a nest; "
                             f"missing {outside.tolist()}")
        self._member = member
        self._overlap = member.sum(axis=1) > 1
        self._first_nest = member & (np.cumsum(member, axis=1) == 1)

        num_base = self.Kf + 2 * self.Kftrans  # Box-Cox terms carry an exponent
        num_lambdas = len(nests)
        self.lambda_mapping = {name: num_base + m for m, name in enumerate(nests)}
        self.alpha_index = num_base + num_lambdas

        # Initialize betas: features + scales + alpha, from this fit's own
        # seeded source instead of the process-wide np.random stream.
        rng = np.random.default_rng(_seed)
        features = rng.random(num_base) * 0.01
        # The scale of a one-alternative nest cancels out of the likelihood,
        # and alpha does nothing without an overlap: hold those where they are.
        estimated = member.sum(axis=0) > 1
        scales = np.where(estimated, rng.random(num_lambdas) + 1, 1.0)
        self.betas = np.concatenate([features, scales, [0.5]])
        self.bounds = (
            [(None, None)] * num_base
            + [(1, None) if free else (1, 1) for free in estimated]
            + [(0.01, 0.99) if self._overlap.any() else (0.5, 0.5)])

    def _log_shares(self, alpha):
        """Log membership shares, shape (J, M); zero outside the nest."""
        others = np.maximum(self._member.sum(axis=1, keepdims=True) - 1, 1)
        share = np.where(self._first_nest, alpha, (1 - alpha) / others)
        return np.where(self._member & self._overlap[:, None], np.log(share), 0.0)

    def _nest_terms(self, betas, X, avail):
        """Log-space pieces of the probabilities, for N cases and M nests."""
        num_base = self.alpha_index - len(self.nests)
        mu = betas[num_base:self.alpha_index]
        V = self._mnl_utility(betas[:num_base], X)
        # u = log(a[j,m] e^V[j]); ``use`` drops non-members and unavailable ones.
        u = V[:, :, None] + self._log_shares(betas[self.alpha_index])
        use = np.broadcast_to(self._member, u.shape)
        if avail is not None:
            use = use & (avail > 0)[:, :, None]
        w = np.where(use, mu * u, -np.inf)
        logS = logsumexp(w, axis=1)  # (N, M); -inf for an empty nest
        has_any = np.isfinite(logS)
        within = np.exp(w - np.where(has_any, logS, 0.0)[:, None, :])  # P(j | m)
        inclusive = logS / mu
        upper = np.exp(inclusive - logsumexp(inclusive, axis=1, keepdims=True))  # P(m)
        return mu, u, np.where(has_any, logS, 0.0), within, upper

    def compute_probabilities(self, betas, X, avail):
        _, _, _, within, upper = self._nest_terms(np.asarray(betas, dtype=float), X, avail)
        return np.einsum('njm,nm->nj', within, upper)

    def get_loglik_and_gradient(self, betas, X, y, weights=None, avail=None):
        """Negative log-likelihood and, with ``return_grad``, its gradient."""
        self.total_fun_eval += 1
        betas = np.asarray(betas, dtype=float)
        mu, u, logS, within, upper = self._nest_terms(betas, X, avail)
        joint = within * upper[:, None, :]  # P(j, m)
        chosen = np.maximum(np.sum(y[:, :, None] * joint, axis=(1, 2)), 1e-300)
        case_w = np.ones(len(chosen)) if weights is None else weights[:, 0]
        loglik = float(np.sum(case_w * np.log(chosen)))
        if not self.return_grad:
            return (-loglik,)

        # ``post`` is P(m | chosen alternative).  ``score_u`` is the derivative
        # with respect to u[j, m]; V and alpha act on the likelihood through u.
        post = np.sum(y[:, :, None] * joint, axis=1) / chosen[:, None]
        score_u = (post[:, None, :] * ((1 - mu) * within + mu * y[:, :, None]) - joint)
        mean_u = np.sum(within * u, axis=1)
        chosen_u = np.sum(y[:, :, None] * u, axis=1)
        d_inclusive = mean_u / mu - logS / mu ** 2
        score_mu = post * (d_inclusive + chosen_u - mean_u) - upper * d_inclusive
        alpha = betas[self.alpha_index]
        d_log_share = np.where(self._first_nest, 1 / alpha, -1 / (1 - alpha))
        d_log_share = d_log_share * (self._member & self._overlap[:, None])

        score_V = case_w[:, None] * score_u.sum(axis=2)
        grad = np.concatenate([
            self._utility_gradient(betas, X, score_V),
            case_w @ score_mu,
            [np.einsum('n,njm,jm->', case_w, score_u, d_log_share)]])

        # A gradient that only pushes against a bound does not count as slope.
        lower, upper_bound = self._bound_arrays()
        blocked = ((betas <= lower) & (grad < 0)) | ((betas >= upper_bound) & (grad > 0))
        self.gtol_res = np.max(np.abs(np.where(blocked, 0.0, grad)))
        return (-loglik, -grad)

    def _utility_gradient(self, betas, X, score_V):
        """Chain rule from the utilities to the features and Box-Cox terms."""
        parts = [np.einsum('nj,njk->k', score_V, X[:, :, self.fxidx])]
        if self.Kftrans > 0:
            Kmax = self.Kf + self.Kftrans
            X_trans = X[:, :, self.fxtransidx]
            exponents = betas[Kmax:Kmax + self.Kftrans]
            parts.append(np.einsum(
                'nj,njk->k', score_V, self.trans_func(X_trans, exponents)))
            parts.append(betas[self.Kf:Kmax] * np.einsum(
                'nj,njk->k', score_V, self.transform_deriv(X_trans, exponents)))
        return np.concatenate(parts)

    def _bound_arrays(self):
        lower = np.array([-np.inf if b[0] is None else b[0] for b in self.bounds])
        upper = np.array([np.inf if b[1] is None else b[1] for b in self.bounds])
        return lower, upper

    def _observed_covariance(self, betas, X):
        """Inverse observed information, as ``(matrix or None, status, message)``.

        A parameter held at a bound has no standard error, so it is treated as
        fixed and its row stays zero.  So is alpha once every nest it touches
        has scale 1, because the model is then a plain logit for any alpha.
        """
        lower, upper = self._bound_arrays()
        held = (betas <= lower + 1e-6) | (betas >= upper - 1e-6)
        scales_held = held[self.alpha_index - len(self.nests):self.alpha_index]
        if scales_held[self._member[self._overlap].any(axis=0)].all():
            held[self.alpha_index] = True
        free = np.flatnonzero(~held)

        columns = []
        return_grad, self.return_grad = self.return_grad, True
        try:
            for i in free:
                step = np.zeros_like(betas)
                step[i] = 1e-5 * max(1.0, abs(betas[i]))
                up, down = (self.get_loglik_and_gradient(
                    betas + s, X, self.y, self.weights, self.avail)[1]
                    for s in (step, -step))
                columns.append((up - down)[free] / (2 * step[i]))
        finally:
            self.return_grad = return_grad
        names = [self._parameter_names()[i] for i in np.flatnonzero(held)]
        message = f"held at a bound or not identified: {', '.join(names)}" if names else ''
        try:
            inverse = self._invert_information(np.array(columns))
        except Exception as exc:
            return None, 'failed', f'Observed information unusable: {exc}'
        covariance = np.zeros((len(betas), len(betas)))
        covariance[np.ix_(free, free)] = inverse
        return covariance, 'observed', message

    def _parameter_names(self):
        num_base = self.alpha_index - len(self.nests)
        base = [str(name) for name in self.Xnames][:num_base]
        base += [f"lambda.{name}" for name in base[self.Kf:]][:num_base - len(base)]
        return base + [f"lambda_{nest}" for nest in self.nests] + ["alpha"]

    def fit(self, **kwargs):
        X = kwargs.get('X', self.X)
        result = self.optimizer(
            kwargs.get('betas', self.betas), X, self.y, self.weights, self.avail,
            self.maxiter, self.ftol, self.gtol, self.jac)
        self._accept_stationary_point(result, X)

        self.Hinv, self.covariance_status, self.covariance_message = (
            self._observed_covariance(np.asarray(result['x'], dtype=float), X)
            if self.return_hess else (None, 'not_requested', ''))
        result['hess_inv'] = self.Hinv

        p = self.compute_probabilities(result['x'], X, self.avail)
        self.ind_pred_prob = p
        self.choice_pred_prob = p
        self.pred_prob = np.mean(p, axis=0)
        self.post_process(result, self._parameter_names(), X.shape[0])
