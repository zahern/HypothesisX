"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
IMPLEMENTATION: HARMONY SEARCH
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""
BACKGROUND - HARMONY SEARCH

Initialization: The algorithm starts by initializing a population of candidate solutions, called "harmonies." 
Each harmony represents a potential solution to the optimization problem.

Improvisation: Similar to musicians trying out different combinations of notes, Harmony Search generates new 
solutions by combining elements from existing harmonies. This is done through a process called "harmony memory 
consideration."

Evaluation: Each newly generated harmony is evaluated based on a fitness function, which measures how 
good the solution is in terms of solving the optimization problem.

Updating Harmony Memory: The best harmonies are selected to update the harmony memory, replacing the worst 
harmonies if they are better.

Memory Consideration: During the improvisation process, the algorithm considers both the current harmonies 
and the memory of the best solutions found so far to guide the search towards better solutions.

Pitch Adjustment: Similar to how musicians adjust their notes to achieve harmony, Harmony Search introduces 
randomness by adjusting certain elements (parameters) of the harmonies. This helps in exploring different
regions of the search space.

Termination: The process continues for a certain number of iterations or until a termination criterion is 
met (e.g., a satisfactory solution is found).

"""

''' ---------------------------------------------------------- '''
''' LIBRARIES                                                  '''
''' ---------------------------------------------------------- '''
#from search import*
try:
    import matplotlib.pyplot as plt
except ImportError:  # plotting is optional; only the harmony plot helpers need it
    class _MissingPyplot:
        def __getattr__(self, name):
            raise ImportError(
                "matplotlib is required for Harmony Search plots; "
                "install it with `pip install matplotlib`."
            )

    plt = _MissingPyplot()
import datetime
import math
import pandas as pd
try:
    from .search import*
except ImportError:
    from search import*

''' ---------------------------------------------------------- '''
''' CONSTANTS                                                  '''
''' ---------------------------------------------------------- '''

sol_keys = ['asvars', 'isvars', 'randvars', 'bcvars', 'corvars', 'bctrans', 'cor']

# `logging` (the module) reaches this namespace via `from .search import*` above,
# but no logger instance did -- log_convergence() called bare `logger.debug(...)`.
logger = logging.getLogger(__name__)

''' ---------------------------------------------------------- '''
''' CLASS FOR HARMONY SEARCH (HS)                              '''
''' ---------------------------------------------------------- '''
class HarmonySearch(Search):
# {
    """ Docstring """

    # ===================
    # CLASS PARAMETERS
    # ===================

    """
    int mem_size: Harmony memory size / Defaults to 10.
    int min_classes: Minimum number of latent classes. Defaults to 1
    int max_classes: Maximum number of latent classes. Defaults to 5
    float min_harm: Minimum harmony memory consideration rate / Defaults to 0.6.
    float max_harm: Maximum harmony memory consideration rate / Defaults to 0.9.
    float max_pitch: Maximum pitch adjustment rate / Defaults to 0.85
    float min_pitch: Minimum pitch adjustment / Defaults to 0.3
    int maxiter: Maximum iteratioms / Defaults to 30.
    float prop_local: Proportion of iterations without local search /  Defaults to 0.8.
    int threshold: Threshold to compare new solution with worst solution / Defaults to 15

    bool termination_override: termination flag that overrides the default / Defaults to False.
        If true, the search will run for each number of latent classes
        between min_classes and max_classes

    iter_prop: Proportion of maxiter after which local search is initiated / float
    """

    # =======================
    # CLASS FUNCTIONS
    # =======================

    """
    1. set_control_parameters()
    2. create_opposite_solution(self, sol);
    3. initialize_memory(self, nb_sols);
    4. build_solution(self, memory, prop);
    5. pitch_adjustment(self, sol, pitch);
    6. get_best_features(self, memory);
    7. local_search(self, improved_harmony, iter, pitch);
    8. improvise(self);
    9. run(self, latent=False);
    10. sort_memory(self, mem);
    11. insert_solution(self, solution):
    """

    ''' ---------------------------------------------------------- '''
    ''' Function. Constructor                                      '''
    ''' ---------------------------------------------------------- '''
    def set_control_parameters(self, max_harm=0.9, min_harm=0.6, max_pitch=0.85, min_pitch=0.3,
        max_mem=10, maxiter=30, threshold=15, prop_local=0.8, generate_plots=False):
    # {
        self.max_harm = max_harm  # Maximum Harmony Memory Considering Rate / float
        self.min_harm = min_harm  # Minimum Harmony Memory Considering Rate / float
        self.max_pitch = max_pitch  # Maximum Pitch Adjusting Rate / float
        self.min_pitch = min_pitch  # Minimum Pitch Adjusting Rate / float
        self.max_mem = max_mem  # Harmony memory size / int
        self.maxiter = maxiter  # Maximum number of iterations / int
        self.threshold = threshold  # Convergence threshold /float
        self.prop_local = prop_local  # Proportion of maxiter
        self.perform_local = int(self.prop_local * self.maxiter)  # When to apply local search
        self.generate_plots = generate_plots
    # }

    def control_parameters(self):
        """Current control values, in the shape set_control_parameters() takes."""
        return dict(
            max_harm=self.max_harm, min_harm=self.min_harm,
            max_pitch=self.max_pitch, min_pitch=self.min_pitch,
            max_mem=self.max_mem, maxiter=self.maxiter,
            threshold=self.threshold, prop_local=self.prop_local,
            generate_plots=self.generate_plots,
        )

    ''' ---------------------------------------------------------- '''
    ''' Function. Constructor                                      '''
    ''' ---------------------------------------------------------- '''
    def __init__(self, param: Parameters, ctrl=None, idnum=None, **kwargs):
    # {
        super().__init__(param)           # Call base class constructor
        self.idnum = idnum or 'HS'

        self.min_classes = getattr(param, 'min_classes', 1)
        self.max_classes = getattr(param, 'max_classes', 5)

        # Unpack ctrl tuple if provided; otherwise use defaults estimated later
        if ctrl is not None:
            max_mem, maxiter, max_harm, min_harm, max_pitch, min_pitch = (
                ctrl + (0.9, 0.6, 0.85, 0.3))[: 6]
            self.set_control_parameters(
                max_mem=int(max_mem),
                maxiter=int(maxiter),
                max_harm=float(max_harm),
                min_harm=float(min_harm),
                max_pitch=float(max_pitch),
                min_pitch=float(min_pitch),
            )
        else:
            self.set_control_parameters()   # default values

        # Accept control kwargs forwarded by call_meta / call_search
        # (e.g. generate_plots, threshold, prop_local). set_control_parameters()
        # rewrites every value from its defaults, so layer the explicit kwargs
        # over whatever ctrl (or the defaults) set instead of letting them reset
        # max_mem / maxiter. Unknown kwargs stay ignored for backward
        # compatibility; call_meta already filters to control parameters.
        _current = self.control_parameters()
        _ctrl_kwargs = {k: v for k, v in kwargs.items() if k in _current}
        if _ctrl_kwargs:
            _current.update(_ctrl_kwargs)
            self.set_control_parameters(**_current)

        self.pitch        = self.max_pitch
        self.memory       = []              # harmony memory
        self.all_solutions = []             # de-duplication list
        self.best_sol     = None            # best solution found
        self.converged    = 0               # evaluation counters (matches SA interface)
        self.not_converged = 0
        self.accepted     = 0
        self.start        = None

        suffix = f'[{idnum}]' if idnum is not None else ''
        self.results_file  = open(f"hs_results{suffix}.txt",  "w")
        self.progress_file = open(f"hs_progress{suffix}.txt", "w")
    # }

    ''' ---------------------------------------------------------------- '''
    ''' Function                                                         '''
    ''' ---------------------------------------------------------------- '''
    def sort_memory(self, mem):
    # {
        if self.param.nb_crit > 1:
            mem = self.non_dominant_sorting(mem)
        else:
            mem = sorted(mem, key=lambda sol: sol.obj(0))  # Call obj() with index 0
        return mem
    # }

    ''' ---------------------------------------------------------------- '''
    ''' Function                                                         '''
    ''' ---------------------------------------------------------------- '''
    def create_opposite_solution(self, sol):
    # {
        opp_sol = self.generate_solution()
        for key in sol_keys:  # Iterate through variable types
        # {
            skip = (not opp_sol[key] or isinstance(opp_sol[key], bool) or getattr(self.param, 'ps_' + key))
            if skip:
                continue  # Skip current loop
            else:
            # {
                opp_sol[key] = [v for v in opp_sol[key] if v not in sol[key]]  # Filter out elements in sol[key]
                if self.param.ps_intercept is None:
                    opp_sol['asc_ind'] = not sol['asc_ind']
            # }
        # }
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if self.param.avail_rvars:
            opp_sol['randvars'] = {k: self.param.generator.choice(self.param.distr)
                                   for k in opp_sol['randvars'] if k in opp_sol['asvars']}
        else:
            opp_sol['randvars'] = {}
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        opp_sol['corvars'] = [corvar for corvar in opp_sol['corvars'] if corvar in opp_sol['randvars']]
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if self.param.avail_bcvars:
            opp_sol['bcvars'] = [bcvar for bcvar in opp_sol['bcvars']
                                 if bcvar in opp_sol['asvars'] and bcvar not in opp_sol['corvars']]
        else:
            opp_sol['bcvars'] = []
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


        self.revise_solution('class_params_spec', opp_sol, sol)
        self.revise_solution('member_params_spec', opp_sol, sol)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        opp_sol = self.repair_solution(opp_sol)
        return opp_sol
    # }

    ''' ---------------------------------------------------------------- '''
    ''' Function. Initialization of harmony search memory                '''
    ''' ---------------------------------------------------------------- '''


    def initialize_memory(self, nb_sols):
        """
        Initialize harmony memory and opposite harmony memory with unique random solutions.

        De-duplicates by model SPECIFICATION (``get_unique_spec``), not by
        objective value (``get_unique``). Criterion 0 is usually BIC (a
        continuous float), but many specs still share an objective value —
        and where the objective is a coarse count (e.g. an ``nsig``-style
        criterion) ``get_unique(mem, 0)`` collapses the whole memory to a
        handful of entries, so the loop burns its entire attempt budget
        without ever reaching ``nb_sols``. Only NEW opposite solutions are
        folded in each pass (the old ``mem += opp_mem`` re-merged and
        re-sorted the whole accumulated ``opp_mem`` every iteration — O(n^2)
        work and needless model fits).
        """
        mem = []
        seen = set()          # spec keys already represented in mem
        max_attempts = 30000  # safety ceiling on outer generation attempts

        def _admit(cand):
            """True if ``cand`` is converged, within BOUND, and a new spec."""
            if cand is None or not abs(cand.obj(0)) < BOUND:
                return False
            k = spec_key(cand)
            if k in seen:
                return False
            seen.add(k)
            mem.append(cand)
            return True

        attempts = 0
        while len(mem) < nb_sols and attempts < max_attempts:
            attempts += 1
            sol = self.generate_solution()  # Generate a solution
            sol, converged = self.evaluate_solution(sol)

            if converged and _admit(sol):
                # Generate one opposite solution and fold it in directly
                opp_sol = self.create_opposite_solution(sol)
                if opp_sol is not None:  # Validate opposite solution before evaluating
                    opp_sol, o_converged = self.evaluate_solution(opp_sol)
                    if o_converged:
                        _admit(opp_sol)

        # Keep the best nb_sols by objective (get_unique_spec sorts by obj(0))
        return get_unique_spec(mem, 0)[:nb_sols]

    ''' ---------------------------------------------------------- '''
    ''' Function. Build new solution using Harmony Memory          '''
    ''' A new solution, could either be built from an existing one '''
    ''' or constructed randomly.                                   '''
    ''' ---------------------------------------------------------- '''
    def build_solution(self, memory, harm_rate):
    # {
        """ Build a new solution using Harmony Memory Consideration.

        For each candidate variable, with probability harm_rate (HMCR), copy
        the value from a randomly selected harmony in memory; otherwise
        generate a random value. This is the standard HS approach.
        """
        new_sol = Solution(nb_crit=self.nb_crit)

        # Collect all candidate variables
        all_as_candidates = list(self.param.asvarnames or [])
        all_is_candidates = list(self.param.isvarnames or [])

        # --- AS variables: for each, decide via HMCR ---
        new_asvars = []
        for var in all_as_candidates:
            if self.param.generator.rand() <= harm_rate:
                # Copy from memory: randomly pick a harmony and take its value for this var
                if memory:
                    chosen = self.param.generator.choice(len(memory))
                    if var in memory[chosen].get('asvars', []):
                        new_asvars.append(var)
            else:
                # Random generation: include with some base probability
                if self.param.generator.rand() < 0.3:  # base inclusion probability
                    new_asvars.append(var)

        # Enforce pre-specified
        new_asvars = sorted(list(set().union(new_asvars, self.param.ps_asvars or [])))
        new_asvars = self.remove_redundant_asvars(new_asvars, self.param.trans_asvars, self.param.asvarnames)
        new_asvars = self.remove_collinear_vars(new_asvars)
        new_asvars = self._apply_mutual_exclusion_filter(new_asvars)
        new_sol['asvars'] = new_asvars

        # --- IS variables: same HMCR logic ---
        new_isvars = []
        for var in all_is_candidates:
            if self.param.generator.rand() <= harm_rate:
                if memory:
                    chosen = self.param.generator.choice(len(memory))
                    if var in memory[chosen].get('isvars', []):
                        new_isvars.append(var)
            else:
                if self.param.generator.rand() < 0.3:
                    new_isvars.append(var)

        new_isvars = sorted(list(set().union(new_isvars, self.param.ps_isvars or [])))
        new_isvars = self.remove_collinear_vars(new_isvars)
        new_isvars = self._apply_mutual_exclusion_filter(new_isvars)
        new_sol['isvars'] = new_isvars

        # --- Derived features (randvars, bcvars, corvars) from chosen harmony ---
        # Pick one reference harmony for derived features
        if memory and (new_asvars or new_isvars):
            ref_sol = memory[self.param.generator.choice(len(memory))]

            # Random coefficients: only for variables that are in asvars
            new_randvars = {k: v for k, v in ref_sol.get('randvars', {}).items() if k in new_asvars}
            new_sol['randvars'] = new_randvars

            # Box-Cox: only for vars in asvars, not in corvars
            ref_bcvars = ref_sol.get('bcvars', [])
            new_bcvars = [v for v in ref_bcvars if v in new_asvars and v not in self.param.ps_corvars]
            new_sol['bcvars'] = new_bcvars

            # Correlation: only for randvars, not bcvars
            ref_corvars = ref_sol.get('corvars', [])
            if ref_corvars:
                new_corvars = [v for v in ref_corvars if v in new_randvars and v not in new_bcvars]
                new_sol['corvars'] = new_corvars
            else:
                new_sol['corvars'] = []

            # Intercept
            new_sol['asc_ind'] = ref_sol.get('asc_ind', False)

            # Latent class specs
            if getattr(self.param, 'allow_latent_corvars', False):
                if ref_sol.get('class_params_spec') is not None:
                    new_sol['class_params_spec'] = copy.deepcopy(ref_sol['class_params_spec'])
                if ref_sol.get('member_params_spec') is not None:
                    new_sol['member_params_spec'] = copy.deepcopy(ref_sol['member_params_spec'])
        else:
            new_sol['randvars'] = {}
            new_sol['bcvars'] = []
            new_sol['corvars'] = []
            new_sol['asc_ind'] = False
            new_sol['class_params_spec'] = None
            new_sol['member_params_spec'] = None

        self._enforce_mutual_exclusion(new_sol)
        return new_sol
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''


    def remove_non_unique_solutions(self):
        """
        Remove non-unique solutions from the harmony memory.
        """
        unique_solutions = set()
        filtered_memory = []
        crit = self.param.criterions[:self.nb_crit]  # Get the relevant criteria
        crits = [i for i in crit]  # Ensure crits is iterable

        for sol in self.memory:
            try:
                # Debugging: Print sol and crit before accessing
                print(f"sol: {sol}")
                print(f"crit: {self.param.criterions}")

                # Ensure all elements in the tuple are hashable
                sol_tuple = tuple(
                    tuple(sol[crits[i]]) if isinstance(sol[crits[i]], list) else sol[crits[i]]
                    for i in range(len(crits))
                )
            except KeyError as e:
                # Handle missing keys
                print(f"KeyError: {e} - sol: {sol}, criteria: {crits}")
                continue  # Skip this solution

            # Add to unique solutions if not already present
            if sol_tuple not in unique_solutions:
                unique_solutions.add(sol_tuple)
                filtered_memory.append(sol)

        self.memory = filtered_memory


    def remove_non_unique_solutions(self):
        """
        Remove non-unique solutions from the harmony memory.
        """
        unique_hashes = set()
        filtered_memory = []

        for sol in self.memory:
            sol_hash = self.create_sol_hash(sol)  # Generate hash for the solution
            if sol_hash not in unique_hashes:
                unique_hashes.add(sol_hash)
                filtered_memory.append(sol)

        self.memory = filtered_memory

    ''' ------------------------------------------------------------ '''
    ''' Function. Insert solution and filter out non-unique solutions'''
    ''' ------------------------------------------------------------ '''
    def insert_solution(self, solution):
    # {
        self.memory.append(copy.deepcopy(solution))
        self.remove_non_unique_solutions()
        self.memory = self.sort_memory(self.memory)
        self.trim_memory()
    # }

    ''' ------------------------------------------------------------ '''
    ''' Function. Trim the harmony memory back down to ``max_mem``.     '''
    '''                                                             '''
    ''' Without this the memory grew for the whole run: the local-search '''
    ''' "make_change_*" moves insert from INNER loops over candidate     '''
    ''' variables, so growth is superlinear in the problem size. Each    '''
    ''' retained solution is a deep copy that shares its fitted model by '''
    ''' reference (see Solution.__deepcopy__), so an untrimmed memory    '''
    ''' pins one whole fitted model per entry — hundreds of MB to many GB '''
    ''' on real datasets. ``max_mem`` is documented as the harmony memory '''
    ''' size but was previously only applied to the INITIAL population.  '''
    ''' ------------------------------------------------------------ '''
    def trim_memory(self):
    # {
        cap = getattr(self, 'max_mem', None)
        if cap is None:
            return
        cap = int(cap)
        if cap <= 0:
            return
        if len(self.memory) > cap:
            self.memory = self.memory[:cap]
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Performs the pitch adjustment operation to       '''
    ''' fine-tune a given solution. In classic HS, this is a       '''
    ''' small perturbation (x_new = x_old +- bw * rand()). For     '''
    ''' discrete model specification, we make SMALL changes:       '''
    ''' toggle one variable, change one distribution, etc.         '''
    ''' ---------------------------------------------------------- '''
    def pitch_adjustment(self, sol, pitch):
    # {
        adjusted_solution = copy.deepcopy(sol)

        # Bandwidth controls how many small changes to make
        # In standard HS: x_new = x_old + bw * randn()
        # Here: bw ~ pitch, make 0-2 small changes
        n_changes = 0
        if self.param.generator.rand() < pitch:
            n_changes = 1
            if self.param.generator.rand() < pitch:
                n_changes = 2

        # Build list of SMALL adjustment operations
        small_adjustments = []

        # AS variable: add one missing or remove one present (small toggle)
        if self.param.asvarnames:
            missing_as = [v for v in self.param.asvarnames if v not in adjusted_solution.get('asvars', [])]
            present_as = [v for v in adjusted_solution.get('asvars', []) if v not in self.param.ps_asvars]
            if missing_as:
                small_adjustments.append(('add_as', lambda s: self._add_one_asvar(s, missing_as)))
            if present_as:
                small_adjustments.append(('rem_as', lambda s: self._remove_one_asvar(s, present_as)))

        # IS variable: similar
        if self.param.isvarnames:
            missing_is = [v for v in self.param.isvarnames if v not in adjusted_solution.get('isvars', [])]
            present_is = [v for v in adjusted_solution.get('isvars', []) if v not in self.param.ps_isvars]
            if missing_is:
                small_adjustments.append(('add_is', lambda s: self._add_one_isvar(s, missing_is)))
            if present_is:
                small_adjustments.append(('rem_is', lambda s: self._remove_one_isvar(s, present_is)))

        # Random coefficient: change distribution of ONE random var
        if self.param.allow_random and adjusted_solution.get('randvars'):
            small_adjustments.append(('chg_dist', self.perturb_distribution))

        # Box-Cox: add/remove one
        if self.param.allow_bcvars:
            missing_bc = [v for v in adjusted_solution.get('asvars', [])
                         if v not in adjusted_solution.get('bcvars', []) and v not in self.param.ps_corvars]
            present_bc = [v for v in adjusted_solution.get('bcvars', []) if v not in self.param.ps_bcvars]
            if missing_bc:
                small_adjustments.append(('add_bc', lambda s: self._add_one_bcvar(s, missing_bc)))
            if present_bc:
                small_adjustments.append(('rem_bc', lambda s: self._remove_one_bcvar(s, present_bc)))

        # Correlation: add/remove one (needs >=2 randvars)
        if self.param.allow_corvars and len(adjusted_solution.get('randvars', {})) >= 2:
            missing_cor = [v for v in adjusted_solution.get('randvars', {})
                          if v not in adjusted_solution.get('corvars', []) and v not in adjusted_solution.get('bcvars', [])]
            present_cor = [v for v in adjusted_solution.get('corvars', []) if v not in self.param.ps_corvars]
            if missing_cor:
                small_adjustments.append(('add_cor', lambda s: self._add_one_corvar(s, missing_cor)))
            if present_cor:
                small_adjustments.append(('rem_cor', lambda s: self._remove_one_corvar(s, present_cor)))

        # Model type change (rare)
        if self.param.avail_models is not None and len(self.param.avail_models) > 1:
            small_adjustments.append(('chg_model', self.perturb_model_t))

        # Hybrid choice (ICLV): measurement model, structural equation and
        # latent-variable membership in the utility.
        if getattr(self.param, 'hybrid_spec', None) and \
                'hybrid_choice' in (self.param.avail_models or []):
            small_adjustments.extend([
                ('hyb_indicator', self.perturb_hybrid_indicator),
                ('hyb_structural', self.perturb_hybrid_structural),
                ('hyb_lv', self.perturb_hybrid_lv),
            ])

        # Apply n_changes small adjustments
        for _ in range(n_changes):
            if not small_adjustments:
                break
            # Pick the index: numpy cannot sample from an array of
            # (name, callable) pairs.
            adj_fn = small_adjustments[
                self.param.generator.randint(len(small_adjustments))][1]
            adjusted_solution = adj_fn(adjusted_solution)

        adjusted_solution['randvars'] = self.normalize_randvars(
            adjusted_solution['asvars'],
            adjusted_solution['randvars'],
        )
        adjusted_solution = self.align_model_with_solution(adjusted_solution)
        adjusted_solution = self.repair_solution(adjusted_solution)
        adjusted_solution, converged = self.evaluate_solution(adjusted_solution)
        return adjusted_solution, converged
    # }

    # --- Helper methods for small single-variable adjustments ---
    def _add_one_asvar(self, sol, candidates):
        var = self.param.generator.choice(candidates)
        return self.perturb_add_asfeature(sol) if hasattr(self, 'perturb_add_asfeature') else sol

    def _remove_one_asvar(self, sol, candidates):
        var = self.param.generator.choice(candidates)
        return self.perturb_remove_asfeature(sol) if hasattr(self, 'perturb_remove_asfeature') else sol

    def _add_one_isvar(self, sol, candidates):
        var = self.param.generator.choice(candidates)
        return self.perturb_add_isfeature(sol) if hasattr(self, 'perturb_add_isfeature') else sol

    def _remove_one_isvar(self, sol, candidates):
        var = self.param.generator.choice(candidates)
        return self.perturb_remove_isfeature(sol) if hasattr(self, 'perturb_remove_isfeature') else sol

    def _add_one_bcvar(self, sol, candidates):
        var = self.param.generator.choice(candidates)
        return self.perturb_add_bcfeature(sol) if hasattr(self, 'perturb_add_bcfeature') else sol

    def _remove_one_bcvar(self, sol, candidates):
        var = self.param.generator.choice(candidates)
        return self.perturb_remove_bcfeature(sol) if hasattr(self, 'perturb_remove_bcfeature') else sol

    def _add_one_corvar(self, sol, candidates):
        var = self.param.generator.choice(candidates)
        return self.perturb_add_corfeature(sol) if hasattr(self, 'perturb_add_corfeature') else sol

    def _remove_one_corvar(self, sol, candidates):
        var = self.param.generator.choice(candidates)
        return self.perturb_remove_corfeature(sol) if hasattr(self, 'perturb_remove_corfeature') else sol

    ''' ---------------------------------------------------------- '''
    ''' Function. Extracts the best features                       '''
    ''' ---------------------------------------------------------- '''
    def get_best_features(self, memory):
    # {
        soln = self.find_best_sol(memory)

        # Copy necessary values from soln dictionary
        best_asvars = soln['asvars'].copy()
        best_isvars = soln['isvars'].copy()
        best_randvars = soln['randvars'].copy()
        best_bcvars = soln['bcvars'].copy()
        best_corvars = soln['corvars'].copy()
        asc_ind = soln['asc_ind']
        best_class_params_spec = soln['class_params_spec'].copy() if soln['class_params_spec'] is not None else None
        best_member_params_spec = soln['member_params_spec'].copy() if soln['member_params_spec'] is not None else None

        # Return a tuple containing eight things
        return (best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, asc_ind, best_class_params_spec,
                best_member_params_spec)
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Used in local_search_1 to local_search_10        '''
    ''' ---------------------------------------------------------- '''
    def make_evaluate_insert(self, _asvars, _isvars, _randvars, _bcvars, _corvars, _asc_ind,
                             _class_params_spec, _member_params_spec):
    # {
        solution = Solution(nb_crit=self.nb_crit, asvars=_asvars, isvars=_isvars, randvars=_randvars, bcvars=_bcvars,
                    corvars=_corvars, asc_ind=_asc_ind, class_params_spec=_class_params_spec,
                    member_params_spec=_member_params_spec)

        revised_solution, converged = self.evaluate_solution(solution)
        if converged:
            self.insert_solution(revised_solution)
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Apply local search to improve a solution         '''
    ''' ---------------------------------------------------------- '''
    # Check whether changing a coefficient distribution improves the kpi
    def make_change_1(self, candidate):
    # {
        # Identify the best solution features
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        # Make changes
        solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars, isvars=best_isvars, randvars=best_randvars, bcvars=best_bcvars,
                            corvars=best_corvars, asc_ind=asc_ind, class_params_spec=best_class_params_spec,
                            member_params_spec=best_member_params_spec)

        revised_solution = self.change_distribution(solution)  # Make a change

        # Revise the following dictionary and lists
        best_randvars = {key: val for key, val in best_randvars.items() if key in best_asvars and val != 'f'}
        best_bcvars = [var for var in best_bcvars if var in best_asvars and var not in self.param.ps_corvars]
        best_corvars = [var for var in best_randvars.keys() if var not in best_bcvars]

        # Make a solution, evaluate it, and insert if converged
        self.make_evaluate_insert(best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, asc_ind,
                            best_class_params_spec, best_member_params_spec)
    # }

    # Check if having a full covariance matrix leads to an improved BIC
    def make_change_2(self, candidate):
    # {
        # Identify the best solution features
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        # Make changes
        best_bcvars = [var for var in best_asvars if var in self.param.ps_bcvars]
        if self.param.ps_cor is None or self.param.ps_cor:
            best_corvars = [var for var in best_randvars if var not in best_bcvars]
        else:
            best_corvars.clear()

        # Make a solution, evaluate it, and insert if converged
        self.make_evaluate_insert(best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, asc_ind,
                          best_class_params_spec, best_member_params_spec)
    # }

    # Check if having all the variables transformed leads to an improvement in BIC
    def make_change_3(self, candidate):
    # {
        # Identify the best solution features
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        # Make changes
        if self.param.ps_bctrans is None or self.param.ps_bctrans:
            best_bcvars = [var for var in best_asvars if var not in self.param.ps_corvars]
        else:
            best_bcvars.clear()

        best_corvars = [var for var in best_randvars.keys() if var not in best_bcvars]

        # Make a solution, evaluate it, and insert if converged
        self.make_evaluate_insert(best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, asc_ind,
                          best_class_params_spec, best_member_params_spec)
    # }

    def make_change_4(self, candidate):
    # {
        # Identify the best solution features
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        if len(best_asvars) < len(self.param.asvarnames):
        # {
            solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars, isvars=best_isvars,
                                randvars=best_randvars, bcvars=best_bcvars,
                                corvars=best_corvars, asc_ind=asc_ind,
                                class_params_spec=best_class_params_spec,
                                member_params_spec=best_member_params_spec)

            solution = self.add_asfeature(solution)
            revised_solution, converged = self.evaluate_solution(solution)
            if converged: self.insert_solution(revised_solution)
        # }
    # }


    def make_change_5(self, candidate):
    # {
        # Identify the best solution features 5
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars, isvars=best_isvars,
                            randvars=best_randvars, bcvars=best_bcvars, corvars=best_corvars, asc_ind=asc_ind,
                            class_params_spec=best_class_params_spec, member_params_spec=best_member_params_spec)

        solution = self.add_isfeature(solution)
        revised_solution, converged = self.evaluate_solution(solution)
        if converged: self.insert_solution(revised_solution)
    # }

    def make_change_6(self, candidate):
    # {
        # Identify the best solution features 6
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars, isvars=best_isvars, randvars=best_randvars,
                            bcvars=best_bcvars, corvars=best_corvars, asc_ind=asc_ind,
                            class_params_spec=best_class_params_spec, member_params_spec=best_member_params_spec)

        if self.param.avail_bcvars: # {
            solution = self.perturb_bcfeature(solution, self.pitch)
            revised_solution, converged = self.evaluate_solution(solution)
            if converged: self.insert_solution(revised_solution)
        # }
    # }

    def make_change_7(self, candidate):
    # {
        # Identify the best solution features
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars, isvars=best_isvars, randvars=best_randvars, bcvars=best_bcvars,
                            corvars=best_corvars, asc_ind=asc_ind, class_params_spec=best_class_params_spec,
                            member_params_spec=best_member_params_spec)

        if self.param.avail_rvars:
        # {
            solution = self.perturb_corfeature(solution)
            revised_solution, converged = self.evaluate_solution(solution)
            if converged:
                self.insert_solution(revised_solution)

            revised_solution = self.perturb_randfeature(solution)
            revised_solution, converged = self.evaluate_solution(revised_solution)
            if converged:
                self.insert_solution(revised_solution)
        # }
    # }

    # Check if changing coefficient distributions improves the solution BIC
    def make_change_8(self, candidate):
    # {
        # Identify the best solution features
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        for var in best_randvars: # {
            if var not in self.param.ps_randvars:
                rm_dist = [distr for distr in self.param.distr if distr != best_randvars[var]]
                best_randvars[var] = self.param.generator.choice(rm_dist)
        # }
        best_randvars = {key: val for key, val in best_randvars.items() if key in best_asvars and val != 'f'}
        best_bcvars = [var for var in best_bcvars if var in best_asvars and var not in self.param.ps_corvars]

        if self.param.ps_cor is None or self.param.ps_cor:
            best_corvars = [var for var in best_randvars.keys() if var not in best_bcvars]
        else:
            best_corvars = []

        if len(best_corvars) < 2:
            best_corvars = []

        solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars, isvars=best_isvars,
                            randvars=best_randvars, bcvars=best_bcvars, corvars=best_corvars,
                            asc_ind=asc_ind, class_params_spec=best_class_params_spec,
                            member_params_spec=best_member_params_spec)
        revised_solution, converged = self.evaluate_solution(solution)

        if converged:
            self.insert_solution(revised_solution)
    # }

    def make_change_9(self, candidate):
    # {
        # Identify the best solution features
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)


        solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars, isvars=best_isvars,
                randvars=best_randvars, bcvars=best_bcvars, corvars=best_corvars, asc_ind=asc_ind,
                class_params_spec=best_class_params_spec, member_params_spec=best_member_params_spec)

        if solution['class_params_spec'] is not None:
        # {
            revised_solution = self.perturb_class_paramfeature(solution)
            revised_solution, converged = self.evaluate_solution(revised_solution)
            if converged:
                self.insert_solution(revised_solution)
        # }
    # }

    def make_change_10(self, candidate):
    # {
        # Identify the best solution features
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, best_class_params_spec, best_member_params_spec = self.get_best_features(candidate)

        solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars, isvars=best_isvars,
                    randvars=best_randvars, bcvars=best_bcvars, corvars=best_corvars, asc_ind=asc_ind,
                    class_params_spec=best_class_params_spec, member_params_spec=best_member_params_spec)

        if solution['member_params_spec'] is not None:
        # {
            revised_solution = self.perturb_member_paramfeature(solution)
            revised_solution, converged = self.evaluate_solution(revised_solution)
            if converged: self.insert_solution(revised_solution)
        # }
    # }

    # ═══════════════════════════════════════════════════════════════════════
    # TAILORED PERTURBATIONS — model-development-style moves (changes 11–18)
    # These mirror how a practitioner actually builds discrete choice models:
    # significance pruning, distribution sweeps, structural hypothesis tests,
    # model progression, ensemble crossover, and feature substitution.
    # ═══════════════════════════════════════════════════════════════════════

    def make_change_11_significance_prune(self, candidate):
        """Model-developer move: remove the least significant variable from
        the best solution (mirrors backward elimination). Then try adding
        the most promising unused variable as compensation."""
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, _, _ = self.get_best_features(candidate)

        # Only prune if we have > 2 AS vars (keep a minimum)
        if len(best_asvars) <= 2:
            return

        # ── Try removing one AS variable ──────────────────────────────
        candidates_to_drop = [v for v in best_asvars
                              if v not in self._get_forced_vars()]
        if not candidates_to_drop:
            return

        # Try each candidate drop (up to 3) — a real modeller tests each removal
        for drop_var in candidates_to_drop[:3]:
            trial_vars = [v for v in best_asvars if v != drop_var]
            trial_randvars = {k: v for k, v in best_randvars.items()
                              if k in trial_vars}
            solution = Solution(nb_crit=self.nb_crit, asvars=trial_vars,
                                isvars=best_isvars, randvars=trial_randvars,
                                bcvars=best_bcvars, corvars=best_corvars,
                                asc_ind=asc_ind)
            solution['model_n'] = candidate[0]['model_n'] if isinstance(candidate, list) and candidate else None
            revised, converged = self.evaluate_solution(solution)
            if converged:
                self.insert_solution(revised)

        # ── Then try adding a new promising variable ──────────────────
        unused = [v for v in self.param.avail_asvars
                  if v not in best_asvars and v not in self.param.ps_asvars]
        if unused:
            add_var = self.param.generator.choice(unused)
            trial_vars = best_asvars + [add_var]
            trial_vars = list(dict.fromkeys(trial_vars))
            solution = Solution(nb_crit=self.nb_crit, asvars=trial_vars,
                                isvars=best_isvars, randvars=best_randvars,
                                bcvars=best_bcvars, corvars=best_corvars,
                                asc_ind=asc_ind)
            revised, converged = self.evaluate_solution(solution)
            if converged:
                self.insert_solution(revised)

    def make_change_12_distribution_sweep(self, candidate):
        """Model-developer move: for each random parameter in the best
        solution, test every alternative distribution. A practitioner
        often asks 'is this log-normal or should it be triangular?'"""
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, _, _ = self.get_best_features(candidate)

        if not best_randvars or len(best_randvars) == 0:
            return

        all_distributions = [d for d in self.param.distr if d != 'f']

        for var_name, current_dist in list(best_randvars.items()):
            alternatives = [d for d in all_distributions if d != current_dist]
            if not alternatives:
                continue
            for alt_dist in alternatives[:len(alternatives)]:
                trial_randvars = dict(best_randvars)
                trial_randvars[var_name] = alt_dist
                solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars,
                                    isvars=best_isvars, randvars=trial_randvars,
                                    bcvars=best_bcvars, corvars=best_corvars,
                                    asc_ind=asc_ind)
                solution['model_n'] = candidate[0]['model_n'] if isinstance(candidate, list) and candidate else 'mixed_logit'
                revised, converged = self.evaluate_solution(solution)
                if converged:
                    self.insert_solution(revised)

    def make_change_13_model_progression(self, candidate):
        """Model-developer move: systematically step up or down the model
        complexity ladder: MNL → NestedLogit → MixedLogit → MixedNested.
        A modeller tests 'does adding nesting improve fit? does adding
        random heterogeneity after nesting improve it further?'"""
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, _, _ = self.get_best_features(candidate)

        current_model = (candidate[0].get('model_n', 'multinomial')
                         if isinstance(candidate, list) and candidate
                         else 'multinomial')

        has_nests = bool(getattr(self.param, 'nests', None))
        has_randvars = bool(best_randvars)

        # Model ladder — try the "next step up" in complexity
        progression = []
        if has_nests:
            progression = ['multinomial', 'nested_logit', 'mixed_nested']
        else:
            progression = ['multinomial', 'mixed_logit']

        # Also consider stepping down (for parsimony)
        for target_model in progression:
            if target_model == current_model:
                continue
            # mixed_nested requires both nests and random params
            if target_model == 'mixed_nested' and not (has_nests and has_randvars):
                continue
            solution = Solution(nb_crit=self.nb_crit, asvars=best_asvars,
                                isvars=best_isvars, randvars=best_randvars,
                                bcvars=best_bcvars, corvars=best_corvars,
                                asc_ind=asc_ind, model_n=target_model)
            revised, converged = self.evaluate_solution(solution)
            if converged:
                self.insert_solution(revised)

    def make_change_14_ensemble_crossover(self, candidate):
        """Model-developer move: combine variables from two top solutions
        (like a modeller synthesising insights from two promising specs).
        Creates four offspring: union, intersection, top-only, second-only."""
        if len(self.memory) < 2:
            return

        memory_sorted = self.sort_memory(self.memory[:])
        sol_a = memory_sorted[0]
        sol_b = memory_sorted[1]

        a_asvars = set(sol_a.get('asvars', []))
        b_asvars = set(sol_b.get('asvars', []))
        a_randvars = sol_a.get('randvars', {})
        b_randvars = sol_b.get('randvars', {})

        # ── Offspring 1: Union of both specs ──
        union_vars = sorted(a_asvars | b_asvars)
        if union_vars:
            merged_randvars = {}
            for v in union_vars:
                if v in a_randvars: merged_randvars[v] = a_randvars[v]
                elif v in b_randvars: merged_randvars[v] = b_randvars[v]
            solution = Solution(nb_crit=self.nb_crit, asvars=union_vars,
                                isvars=sol_a.get('isvars', []),
                                randvars=merged_randvars,
                                bcvars=[], corvars=[],
                                asc_ind=sol_a.get('asc_ind', False))
            revised, converged = self.evaluate_solution(solution)
            if converged:
                self.insert_solution(revised)

        # ── Offspring 2: Intersection (core stable variables) ──
        inter_vars = sorted(a_asvars & b_asvars)
        if inter_vars and len(inter_vars) >= 2:
            inter_randvars = {v: a_randvars[v] for v in inter_vars
                              if v in a_randvars}
            solution = Solution(nb_crit=self.nb_crit, asvars=inter_vars,
                                isvars=sol_a.get('isvars', []),
                                randvars=inter_randvars,
                                bcvars=[], corvars=[],
                                asc_ind=sol_a.get('asc_ind', False))
            revised, converged = self.evaluate_solution(solution)
            if converged:
                self.insert_solution(revised)

    def make_change_15_feature_substitution(self, candidate):
        """Model-developer move: substitute one base feature for a
        correlated alternative. E.g. swap ln_dest_trips for
        osm_destination_pull, or swap ln_dist for a spline/knot."""
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, _, _ = self.get_best_features(candidate)

        # Pre-check: identify substitution groups among available variables
        # (variables that measure the same construct differently)
        subst_groups = self._build_substitution_groups(best_asvars)

        if not subst_groups:
            return

        for original, replacement in subst_groups:
            trial_vars = [replacement if v == original else v
                          for v in best_asvars]
            trial_randvars = {replacement if k == original else k: v
                              for k, v in best_randvars.items()}
            solution = Solution(nb_crit=self.nb_crit, asvars=trial_vars,
                                isvars=best_isvars, randvars=trial_randvars,
                                bcvars=best_bcvars, corvars=best_corvars,
                                asc_ind=asc_ind)
            solution['model_n'] = candidate[0]['model_n'] if isinstance(candidate, list) and candidate else None
            revised, converged = self.evaluate_solution(solution)
            if converged:
                self.insert_solution(revised)

    def make_change_16_structural_hypothesis(self, candidate):
        """Model-developer move: test a structural hypothesis by taking
        one origin profile and sweeping across ALL destination attributes.
        'Does bike ownership moderate sensitivity to every destination
        feature, or just distance?'"""
        best_asvars, best_isvars, best_randvars, best_bcvars, best_corvars, \
            asc_ind, _, _ = self.get_best_features(candidate)

        # Find which origin profiles are currently used via interactions
        active_origins = set()
        for v in best_asvars:
            if v.startswith('inter__prop_'):
                parts = v.replace('inter__', '').split('__')
                if len(parts) >= 1:
                    active_origins.add(parts[0])

        if not active_origins:
            return

        # Pick one active origin profile to sweep
        origins_list = sorted(active_origins)
        origin = self.param.generator.choice(origins_list)

        # For this origin, add interactions with every OTHER destination attr
        # that isn't already present (structural completeness hypothesis)
        for var_name in self.param.avail_asvars:
            if not var_name.startswith('inter__'):
                continue
            if var_name in best_asvars:
                continue
            if origin not in var_name:
                continue

            trial_vars = best_asvars + [var_name]
            trial_vars = list(dict.fromkeys(trial_vars))
            trial_vars = self.remove_collinear_vars(trial_vars)
            solution = Solution(nb_crit=self.nb_crit, asvars=trial_vars,
                                isvars=best_isvars, randvars=best_randvars,
                                bcvars=best_bcvars, corvars=best_corvars,
                                asc_ind=asc_ind)
            revised, converged = self.evaluate_solution(solution)
            if converged:
                self.insert_solution(revised)

    def _build_substitution_groups(self, asvars):
        """Identify groups of variables that measure similar constructs
        and can be substituted for one another."""
        groups = []
        # Group 1: destination size measures (composite measures only)
        size_measures = [v for v in asvars
                         if v in {'ln_dest_trips', 'osm_destination_pull',
                                  'acdc_aggl', 'osm_poi_intensity'}]
        for i in range(len(size_measures)):
            for j in range(i + 1, len(size_measures)):
                groups.append((size_measures[i], size_measures[j]))

        # Group 2: distance-related measures
        dist_measures = [v for v in asvars
                         if v in {'ln_dist', 'dist_km',
                                  'acdc_nearest_dest_km', 'acdc_weighted_mean_dist_km'}]
        for i in range(len(dist_measures)):
            for j in range(i + 1, len(dist_measures)):
                groups.append((dist_measures[i], dist_measures[j]))

        # Group 3: OSM amenity measures
        osm_measures = [v for v in asvars
                        if v.startswith('osm_') and not v.startswith('osm_dest')]
        for i in range(len(osm_measures)):
            for j in range(i + 1, len(osm_measures)):
                groups.append((osm_measures[i], osm_measures[j]))

        return groups

    def _get_forced_vars(self):
        """Return list of variables that must never be removed."""
        forced = set()
        forced.update(getattr(self.param, 'ps_asvars', []))
        forced.update(getattr(self.param, 'ps_isvars', []))
        if hasattr(self.param, 'pres_spec_constr') and self.param.pres_spec_constr:
            forced.update(self.param.pres_spec_constr.get('force_include', []))
        return forced

    def local_search_developer(self, iter: int, phase: str = 'early'):
        """
        Run developer-style local improvement moves on the top solutions.
        Phase determines which moves are used:
          - early (first 40%): broad exploration (structural sweep, substitutions)
          - mid  (40-70%): refinement (significance pruning, distribution sweep)
          - late (70-100%): convergence (model progression, ensemble crossover)
        """
        if len(self.memory) < 2:
            return

        memory_sorted = self.sort_memory(self.memory[:])
        top_n = min(5, len(memory_sorted))
        candidates = memory_sorted[:top_n]

        # Weight schedule: more moves in mid/late phases
        if phase == 'early':
            moves = [self.make_change_16_structural_hypothesis,
                     self.make_change_15_feature_substitution]
            per_candidate = 1
        elif phase == 'mid':
            moves = [self.make_change_11_significance_prune,
                     self.make_change_12_distribution_sweep,
                     self.make_change_15_feature_substitution]
            per_candidate = 2
        else:
            moves = [self.make_change_13_model_progression,
                     self.make_change_14_ensemble_crossover,
                     self.make_change_11_significance_prune]
            per_candidate = 3

        for cand in candidates[:per_candidate]:
            for move in moves:
                try:
                    move(cand)
                except Exception:
                    pass

    def local_search(self):
    # {
        # ── Phase-aware local search ─────────────────────────────────
        # Uses the current improvisation progress to switch between
        # exploration (early), refinement (mid), and convergence (late).
        progress = getattr(self, '_improv_iter', 0) / max(self.maxiter, 1)
        if progress < 0.4:
            phase = 'early'
        elif progress < 0.7:
            phase = 'mid'
        else:
            phase = 'late'
        self.local_search_developer(0, phase=phase)

        # Also run the original local search changes (1-10) at reduced rate
        candidate = [sol for sol in self.memory if abs(sol.obj(0)) < BOUND]
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''
    def log_convergence(self, memory):
    # {
        # self.param.criterions is a list of (name, sign) tuples, e.g.
        # [('bic', -1)] or [('bic', -1), ('mae', -1)] -- crit_names are just
        # the names, used to index into each solution dict.
        crit_names = [c[0] for c in self.param.criterions[:self.nb_crit]]

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Filter out poor solutions:
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if len(crit_names) >= 2:
            filtered_memory = [sol for sol in memory
                                if abs(sol[crit_names[0]]) < BOUND and abs(sol[crit_names[1]]) < BOUND]
        else:
            filtered_memory = [sol for sol in memory if abs(sol[crit_names[0]]) < BOUND]
        # OR,
        # filtered_memory = [sol for sol in memory if abs(sol.obj(0)) < BOUND and abs(sol.obj(1)) < BOUND]

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Sort the new list of solutions by 'sol_num':
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        filtered_memory = sorted(filtered_memory, key=lambda sol: sol['sol_num'])

        # ~~~~~~~~~~~~~~~~~~~~~~~~~
        # Record the best obj val
        # ~~~~~~~~~~~~~~~~~~~~~~~~~
        best_val = self.get_best_val(self.param.criterions, filtered_memory)
        all_val = self.get_all_val(self.param.criterions, filtered_memory)
        for i in range(self.nb_crit):
            logger.debug(f"Best points (obj {i}): {best_val[i]}") # Log the ith value

        return all_val, best_val
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function  Conduct harmony memory consideration             '''
    ''' pitch adjustment, and local search                         '''
    ''' This function tracks the progress of the optimization      '''
    ''' process by recording the score of the best and current     '''
    ''' solutions at each iteration                                '''
    ''' ---------------------------------------------------------- '''
    def improvise(self):
    # {
        best, current = [], []
        for iter in range(self.maxiter):
        # {
            self._improv_iter = iter  # track for phase-aware local search

            # Compute consideration rate and pitch value
            # This code introduces oscillations (a.k.a., variations) based on the iteration number.
            # The previous gate used math.sin(iter) with iter in radians, whose sign flips every
            # ~3 iterations — zeroing harm_rate/pitch (and thus disabling memory consideration
            # and pitch adjustment) for about half of all iterations. Use a smooth full-run
            # modulation in [0.5, 1.0] instead so the rates oscillate but never switch off.
            _modulation = 0.75 + 0.25 * math.cos(2 * math.pi * iter / max(self.maxiter, 1))
            self.harm_rate = (self.min_harm + ((self.max_harm - self.min_harm) / self.maxiter) * iter) * _modulation
            self.pitch = (self.min_pitch + ((self.max_pitch - self.min_pitch) / self.maxiter) * iter) * _modulation

            new_sol = self.build_solution(self.memory, self.harm_rate) # Create a single new solution and perform an adjustment
            curr_sol, converged = self.pitch_adjustment(new_sol, self.pitch)   # Perform additional perturbations
            if converged:
            # {
                self.insert_solution(curr_sol)

                # Phase-aware local search: every 10 iterations, run
                # developer-style moves on the top solutions
                if iter > 0 and iter % 10 == 0 and len(self.memory) >= 2:
                    self.local_search()
            # }
        # }

        all_val, obj_val = self.log_convergence(self.memory)
        if self.generate_plots:
            try:
                self.plot_results(self.memory, all_val, obj_val)
            except Exception as exc:
                logger.warning(f"Convergence plot failed (non-fatal, search result unaffected): {exc}")
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.  Discard non-convergent solutions                 '''
    ''' ---------------------------------------------------------- '''
    def screen_solutions(self, solutions):
    # {
        feasible_solutions = []
        if solutions is not None:
        # {
            for sol in solutions:
            # {
                new_sol = copy.deepcopy(sol)
                new_sol = self.increase_sol_by_one_class(new_sol)
                new_sol.pop('class_num')    # Remove 'class_num'
                new_sol, converged = self.evaluate_solution(new_sol)
                if converged:
                    feasible_solutions.append(new_sol)
            # }
        # }
        return feasible_solutions
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function. Code used in "self.run_search"                   '''
    ''' ---------------------------------------------------------- '''
    def extract_parameter(self):
    # {
        avail, avail_latent = self.param.avail, self.param.avail_latent
        weights = self.param.weights
        alt_var = self.param.alt_var
        choice_id = self.param.choice_id
        ind_id = self.param.ind_id

        if self.nb_crit > 1:
        # {
            if self.param.avail is not None:
                avail = np.vstack((self.param.avail, self.param.test_avail))

            if self.param.avail_latent is not None:
            # {
                avail_latent = make_list(None, self.param.num_classes)  # i.e., [None] * self.param.num_classes
                for ii, avail_latent_ii in enumerate(self.param.avail_latent):
                    # {
                    if avail_latent_ii is not None:
                        avail_latent[ii] = np.vstack((avail_latent_ii, self.param.test_avail_latent[ii]))
                # }
            # }

            if self.param.weights is not None:
                weights = np.concatenate((self.param.weights, self.param.test_weight_var))

            if self.param.alt_var is not None:
                alt_var = np.concatenate((self.param.alt_var, self.param.test_alt_var))

            if self.param.choice_id is not None:
                choice_id = np.concatenate((self.param.choice_id, self.param.test_choice_id))

            if self.param.ind_id is not None:
                ind_id = np.concatenate((self.param.ind_id, self.param.test_ind_id))
        # }
        return  avail, weights, alt_var, choice_id, ind_id, avail_latent
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def extract_from_sol(self, sol):
    # {
        asvarnames, isvarnames, randvars, bcvars, corvars, intercept, \
            class_params_spec, member_params_spec = self.get_components(sol)

        # Revise varnames
        if self.param.latent_class:
            varnames = np.concatenate(class_params_spec + member_params_spec + [isvarnames])
            varnames = np.unique(varnames)
        else:
            varnames = asvarnames + isvarnames

        # Delete '_inter' bug fix
        if '_inter' in varnames:
            varnames = np.delete(varnames, np.argwhere(varnames == '_inter'))

        return varnames, asvarnames, isvarnames, randvars, bcvars, corvars, \
            intercept, class_params_spec, member_params_spec
    # }

    # call if self.param.multi_objective?
    def test_best_solution(self, best_sol):
    # {
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Sort memory and extract features
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        best_varnames, best_asvarnames, best_isvarnames, best_randvars, best_bcvars, best_corvars, \
            best_intercept, best_class_params_spec, best_member_params_spec = self.extract_from_sol(best_sol)

        avail_all, weights_all, alt_var_all, choice_id_all, ind_id_all, avail_latent_all = self.extract_parameter()

        df_all = pd.concat([self.param.df, self.param.df_test], ignore_index=True)
        y = self.param.choices + self.param.test_choices
        X = df_all[best_varnames]

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Define appropriate model and fit coefficients
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if bool(best_randvars):
        # {
            if self.param.latent_class:
                """
                Note template: search::fit_lcmm(X, y, varnames, isvars, class_params_spec, member_params_spec, num_classes,
                    alts, ids, panels, bcvars, randvars, corvars, maxiter, gtol, avail, weights)
                """
                model = self.fit_lcmm(X, y, best_varnames, best_isvarnames, best_class_params_spec,
                    best_member_params_spec, self.param.num_classes, alt_var_all, choice_id_all,
                    ind_id_all, best_bcvars, best_randvars, best_corvars,
                    self.param.maxiter, self.param.gtol, avail_all, weights_all)
            else:
                """
                Note template: search::fit_mxl(X, y, varnames, alts, isvars, transvars, ids, panels, randvars, corvars,
                    fit_intercept, n_draws, weights, avail, base_alt,  maxiter, seed, ftol, gtol, save_fitted_params)
                """
                model = self.fit_mxl(X, y, best_varnames, alt_var_all, best_isvarnames, best_bcvars,
                    choice_id_all, ind_id_all, best_randvars, best_corvars, best_intercept,
                    self.param.n_draws, None, None, None, 2000, None, 1e-6, 1e-6, False)
            # }
        # }
        else:
        # {
            if self.param.latent_class:
                """ 
                Note template: search::fit_lcm(X, y, varnames, class_params_spec, member_params_spec, num_classes, ids,
                transvars, maxiter, gtol, gtol_membership_func, avail, avail_latent, intercept_opts, weights, seed,
                alts, ftol_lccm, base_alt)
                """
                seed = self.param.generator.randint(2 ** 31 - 1)
                model = self.fit_lcm(X, y, best_varnames, best_class_params_spec, best_member_params_spec,
                    self.param.num_classes, choice_id_all, best_bcvars, self.param.maxiter,
                    self.param.gtol, self.param.gtol_membership_func, avail_all, avail_latent_all,
                    self.param.intercept_opts, weights_all, seed, None, 1e-6, None)

            else:
                """
                Note template: search::fit_mnl(X, y, varnames, isvars, alts, ids, transvars, fit_intercept,
                    weights, avail, base_alt, maxiter, ftol, gtol, seed)
                """
                model = self.fit_mnl(X, y, best_varnames, best_isvarnames, alt_var_all,
                    choice_id_all, best_bcvars, best_intercept, None, None, None, 2000, 1e-6, 1e-6, None)
        # }

        report_model_statistics(self.results_file, model)  # Output the model statistics
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def log_solutions(self, solutions):
    # {
        if self.nb_crit == 1:
        # {
            all_solutions = sorted(solutions, key=lambda sol: sol.obj(0))
            best_sols = all_solutions[:self.max_mem]
            best_sol = best_sols[0]
            logger.info("Model with best score had {} classes".format(self.max_classes))
            logger.info("Best solution")
            for k, v in best_sol.items():
                logger.info(f"{k}: {v}")
        # }
        else:
        # {
            fronts = self.get_fronts(solutions)
            pareto = self.get_pareto(fronts, solutions)
            all_solutions = self.non_dominant_sorting(solutions)
            logger.info("Models in Pareto front had at most {} classes".format(self.max_classes))
            logger.info("Best models in Pareto front")
            for i, sol in enumerate(pareto):
            # {
                logger.info(f'Best solution - {i}')
                for k, v in sol.items():
                    logger.info(f"{k}: {v}")
            # }
            best_sol = all_solutions[0]
            logger.info(f"Best solution with {best_sol['class_num']} classes")
            for k, v in best_sol.items():
                logger.info(f"{k}: {v}")
        # }
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def run_search(self, existing_sols=None):
    # {
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Combine solutions into one list
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        existing_memory = self.screen_solutions(existing_sols)  # Screen out non convergent solutions
        generated_memory = self.initialize_memory(self.max_mem)  # Generate some solutions

        # OPTIONAL: CREATE max(max_mem - existing, 0) NEW SOLUTIONS?

        init_memory = generated_memory + existing_memory    # Aggregate solution lists
        # De-duplicate by SPECIFICATION, not objective value: get_unique(init_memory, 0)
        # drops every candidate sharing an obj(0) value with one already kept, which
        # silently shrinks the memory below max_mem (most acute when criterion 0 is
        # a coarse value like an nsig-style count rather than BIC).
        unique_memory = get_unique_spec(init_memory, 0)  # Remove duplicate specifications
        for sol in unique_memory:
            sol.data['is_initial_sol'] = True  # Set solution status

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Sort memory by first objective or by Pareto ranking and retain specified number
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        memory_sorted = self.sort_memory(unique_memory)
        memory = memory_sorted[:self.max_mem]
        self.memory = memory.copy()

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Generate new solutions by combining elements from existing ones
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        self.improvise()

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Copy, Sort & Test
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        memory = self.memory.copy()
        improved_memory = self.sort_memory(memory)
        best_sol = improved_memory[0]
        self.test_best_solution(best_sol)

        # ~~~~~~~~~~~~~~~~
        # Perform logging
        # ~~~~~~~~~~~~~~~~
        import time as _time
        logger.info("Improved harmony: {}".format(improved_memory))
        logger.info("Search ended at: {}".format(str(_time.ctime())))

        return improved_memory
    # }


    def run_search_latent(self, override=False):
    # {
        prev, best_model_idx = infinity, 0
        all_solutions, solutions = [], []

        for q in range(self.min_classes, self.max_classes + 1):
        # {
            self.param.num_classes = q
            self.param.latent_class = False if q == 1 else True
            solutions = self.run_search(existing_sols=all_solutions)

            # This code iterates over each dictionary sol in the solutions list and updates
            # the value associated with the key 'class_num' to q. The use of a list
            # comprehension avoids the need for an explicit loop.
            [sol.update({'class_num': q}) for sol in solutions]

            # Aggregate solutions
            all_solutions = all_solutions + solutions

            if self.param.nb_crit > 1:
            # {
                all_solutions = self.non_dominant_sorting(all_solutions)
                fronts = self.get_fronts(all_solutions)
                pareto = self.get_pareto(fronts, all_solutions)
                self.pareto_front = pareto

                # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                # Check if a solution with q classes is in the Pareto front
                # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                pareto_class_nums = [sol['class_num'] for sol in pareto]
                stop_run = max(pareto_class_nums) != q
                if stop_run and not override:
                    logger.info(f"Stopping search at {q} classes")
                    break  # Exit the loop immediately

                best_model_idx += 1
            # }
            else:
            # {
                all_solutions = sorted(solutions, key=lambda sol: sol.obj(0))
                best_solution = all_solutions[0]  # assume already sorted
                if best_solution.obj(0) < prev or override:
                # {
                    best_model_idx += 1
                    prev = best_solution.obj(0)
                # }
                else:  # {
                    break  # Exit the loop immediately
                # }
            # }
        # }
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        self.log_solutions(all_solutions)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        best_val, all_val, all_val_classes = self.post_process(all_solutions)

        if self.generate_plots:
            self.plot_results_latent(all_solutions, best_val, all_val, all_val_classes)

        return all_solutions
    # }


    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''
    def plot_multi(self, solutions, all_val):
    # {
        crit = self.param.criterions[:self.nb_crit]
        fig, ax = plt.subplots()

        # ~~~~~~~~~~~
        # LINE 1
        # ~~~~~~~~~~~
        scaled_val = np.log(all_val[1]) if crit[1] == 'MAE' else all_val[1]
        line_1 = ax.scatter(all_val[0], scaled_val, label="All solutions", marker='o')

        # ~~~~~~~~~~~
        # LINE 2
        # ~~~~~~~~~~~
        init_solns = [sol for sol in solutions if abs(sol.obj(0)) < BOUND]
        init_0 = [sol[crit[0]] for sol in init_solns]
        init_1 = [sol[crit[1]] for sol in init_solns]
        line_2 = ax.scatter(init_0, init_1, label="Initial solutions", marker='x')

        # ~~~~~~~~~~~~~~~~~~~~
        # PARETO CALCULATIONS
        # ~~~~~~~~~~~~~~~~~~~~
        fronts = self.get_fronts(solutions)
        pareto = self.get_pareto(fronts, solutions)
        self.pareto_front = [sol for sol in pareto if abs(sol.obj(0)) < BOUND]  # Store filtered
        pareto_0 = np.array([sol.obj(0) for sol in pareto])
        pareto_1 = np.array([sol.obj(1) for sol in pareto])
        pareto_1 = np.log(pareto_1) if crit[1] == 'MAE' else pareto_1

        # ~~~~~~~~~~~
        # LINE 3
        # ~~~~~~~~~~~
        line_3 = ax.scatter(pareto_0, pareto_1, label="Pareto Front", marker='o')

        # ~~~~~~~~~~~
        # LINE 4
        # ~~~~~~~~~~~
        # Determine the indices that would sort the pareto_0 array in ascending order.
        # These indices represent the positions of elements in the original array.
        pareto_idx = np.argsort(pareto_0)
        line_4 = ax.plot(pareto_0[pareto_idx], pareto_1[pareto_idx], color="r", label="Pareto Front")

        # ~~~~~~~~~~~
        # ALL LINES
        # ~~~~~~~~~~~
        all_lines = (line_1, line_2, line_4[0])

        labels = [line.get_label() for line in all_lines]
        log_str = 'log' if crit[1] == 'MAE' else ''
        ax.set_xlabel(f"{crit[0]} - Training dataset")
        ax.set_ylabel(f"{crit[1]} - Testing dataset")
        lgd = ax.legend(all_lines, labels, loc='upper right', bbox_to_anchor=(0.5, -0.1))
        current_time = datetime.datetime.now().strftime("%d%m%Y-%H%M%S")
        latent_info = "_" + str(self.param.num_classes) + "_classes_" if (self.param.num_classes > 1) else "_"
        plot_filename = self.code_name + "_" + latent_info + current_time + "_MOOF.png"
        plt.savefig(plot_filename, bbox_extra_artists=(lgd,), bbox_inches='tight')
    # }

    def plot_multi_latent(self, solutions, all_val_classes):
    #
        crit = self.param.criterions[:self.nb_crit]

        fronts = self.get_fronts(solutions)
        pareto = self.get_pareto(fronts, solutions)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        fig, ax = plt.subplots()
        lns_all = []
        for q in range(self.min_classes,self.max_classes):
        # {
            class_label = "All solutions - " + str(q) + " classes"
            if q == 1:
                class_label = "All solutions - " + str(q) + " class"
            lns = ax.scatter(all_val_classes[0][q], all_val_classes[1][q], label=class_label, marker='o')
            lns_all.append(lns)
        # }
        # ~~~~~~~~~~~
        # LINE 2
        # ~~~~~~~~~~~
        init_val = [[] for _ in range(self.nb_crit)]
        init_sols = [sol for sol in solutions if sol.obj(0) < BOUND and sol['is_initial_sol']]
        init_val[0] = [sol.obj(0) for sol in init_sols]
        if crit[0] == 'MAE': init_val[1] = np.log(init_val[1])
        init_val[1] = [sol.obj(1) for sol in init_sols]
        if crit[1] == 'MAE': init_val[1] = np.log(init_val[1])
        lns2 = ax.scatter(init_val[0], init_val[1], label="Initial solutions", marker='x', color='black')

        # ~~~~~~~~~~~
        # LINE 4
        # ~~~~~~~~~~~
        pareto = [pareto for _, pareto in enumerate(pareto) if np.abs(pareto.obj(0)) < BOUND]
        logger.info('Final Pareto: {}'.format(str(pareto)))
        pareto_0 = np.array([par.obj(0) for par in pareto])
        pareto_1 = np.array([par.obj(1) for par in pareto])
        log_str = ''
        if crit[1] == 'MAE':
            pareto_1 = np.log(pareto_1)
            log_str = 'log'

        pareto_idx = np.argsort(pareto_0)
        lns4 = ax.plot(pareto_0[pareto_idx], pareto_1[pareto_idx], color="r", label="Pareto Front")

        # ~~~~~~~~~~~
        # ALL LINES
        # ~~~~~~~~~~~
        lns = (*lns_all, lns2, lns4[0])

        labs = [l_pot.get_label() for l_pot in lns]
        ax.set_xlabel(f"{crit[0]} - Training dataset")
        ax.set_ylabel(f"{log_str} {crit[1]} - Testing dataset")
        lgd = ax.legend(lns, labs, loc='upper center', bbox_to_anchor=(0.5, -0.1))
        current_time = datetime.datetime.now().strftime("%d%m%Y-%H%M%S")
        plot_filename = self.code_name + "_" + current_time + "_MOOF.png"
        plt.savefig(plot_filename, bbox_extra_artists=(lgd,), bbox_inches='tight')
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''
    def plot_single(self, all_val, best_val):
    # {
        fig, ax1 = plt.subplots()
        ax2 = ax1.twinx()
        ax1.xaxis.get_major_locator().set_params(integer=True)

        # self.param.criterions is a list of (name, sign) tuples -- crit_names
        # are just the names, used in axis labels below.
        crit_names = [c[0] for c in self.param.criterions[:self.nb_crit]]
        label = "Solution estimated at current iteration (" + crit_names[0] + ")"
        line_1 = ax1.plot(np.arange(len(all_val[0])), all_val[0], label=label)

        label = "Best solution in memory at current iteration (" + crit_names[0] + ")"
        line_2 = ax1.plot(np.arange(len(best_val[0])), best_val[0], label=label, linestyle="dotted")

        all_lines = line_1 + line_2
        ax1.set_ylabel(crit_names[0])

        # Second axis only applies to multi-objective runs (a second criterion).
        if len(crit_names) >= 2 and len(best_val) >= 2:
            label = "In-sample LL of best solution in memory at current iteration"
            line_3 = ax2.plot(np.arange(len(best_val[1])), best_val[1], label=label, linestyle="dashed")
            all_lines = all_lines + line_3
            ax2.set_ylabel(crit_names[1])

        labels = [line.get_label() for line in all_lines]
        handles, _ = ax1.get_legend_handles_labels()
        lgd = ax1.legend(all_lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.1))
        ax1.set_xlabel("Iterations")
        current_time = datetime.datetime.now().strftime("%d%m%Y-%H%M%S")
        num_classes = getattr(self.param, 'num_classes', 1)
        latent_info = "_" + str(num_classes) + "_classes_" if num_classes > 1 else "_"
        plot_filename = self.code_name + "_" + latent_info + current_time + "_SOOF.png"
        plt.savefig(plot_filename, bbox_extra_artists=(lgd,), bbox_inches='tight')
    # }

    def plot_single_latent(self, best_val, all_val, all_val_classes):
    # {
        fig, ax1 = plt.subplots()
        ax2 = ax1.twinx()
        ax1.xaxis.get_major_locator().set_params(integer=True)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        counter = 0
        max_0 = np.max(all_val[0])
        for q in range(self.min_classes, self.max_classes):
        # {
            num_sols_in_class = len(all_val_classes[0][q])
            ax1.axvline(x=counter, color='r', linestyle='--')
            if q == 1: line_text = '1 class'
            else:  line_text = str(q) + ' classes'
            ax1.text(counter, max_0, line_text)
            counter += num_sols_in_class
        # }
        all_val[0] = np.concatenate(np.array(all_val_classes[0]))

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        crit = self.param.criterions[:self.nb_crit]
        label ="Solution estimated at current iteration (" + crit + ")"
        line_1 = ax1.plot(np.arange(len(all_val[0])), all_val[0], label=label)

        label = "Best solution in memory at current iteration (" + crit + ")"
        line_2 = ax1.plot(np.arange(len(best_val[0])), best_val[0], label=label, linestyle="dotted")

        label = "In-sample LL of best solution in memory at current iteration"
        line_3 = ax2.plot(np.arange(len(best_val[1])), best_val[1], label=label, linestyle="dashed")

        all_lines = line_1 + line_2 + line_3

        labels = [line.get_label() for line in all_lines]
        handles, _ = ax1.get_legend_handles_labels()
        lgd = ax1.legend(all_lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.1))
        ax1.set_xlabel("Iterations")
        ax1.set_ylabel(crit[0])
        ax2.set_ylabel(crit[1])
        current_time = datetime.datetime.now().strftime("%d%m%Y-%H%M%S")
        num_classes = getattr(self.param, 'num_classes', 1)
        latent_info = "_" + str(num_classes) + "_classes_" if num_classes > 1 else "_"
        plot_filename = self.code_name + "_" + latent_info + current_time + "_SOOF.png"
        plt.savefig(plot_filename, bbox_extra_artists=(lgd,), bbox_inches='tight')
    # }

    ''' ---------------------------------------------------------- '''
    ''' Function                                                   '''
    ''' ---------------------------------------------------------- '''
    def post_process(self, solutions):
    # {
        valid_solutions = [sol for sol in solutions if sol.obj(0) < BOUND]
        valid_solutions = sorted(valid_solutions, key=lambda sol: sol['sol_num'])

        all_val_classes, all_val = [[] for _ in range(self.nb_crit)]
        for q in range(self.min_classes, self.max_classes + 1):
        # {
            for i in range(self.nb_crit):
            # {
                all_val[i] = [sol.obj(i) for sol in valid_solutions if sol['class_num'] == q]
                crit = self.param.crit(i)
                if crit == 'MAE': all_val[i] = np.log(all_val[i])
                all_val_classes[i].append(all_val[i])
            # }
        # }

        best_val = [[] for _ in range(self.nb_crit)]
        for i in range(self.nb_crit):
            best_val[i] = self.get_best_val(self.param.criterions, all_val_classes[i])

        return best_val, all_val, all_val_classes
    # }
    ''' ---------------------------------------------------------- '''
    ''' Function.                                                  '''
    ''' ---------------------------------------------------------- '''
    def plot_results(self, solutions, all_val, best_val):
    # {
        # Both call sites (harmony.py improvise(), hspbil.py improvise()) call
        # this as plot_results(memory, all_val, best_val) -- i.e. the
        # log_convergence() return order -- not (solutions, best_val, all_val)
        # as the parameter names previously implied; renamed to match reality.
        if self.nb_crit == 1:
            self.plot_single(all_val, best_val)
        else:
            self.plot_multi(solutions, all_val)
    # }

    def plot_results_latent(self, solutions, best_val, all_val, all_val_classes):
    # {
        if self.nb_crit == 1:
            self.plot_single_latent(best_val, all_val, all_val_classes)
        else:
            self.plot_multi_latent(solutions, all_val_classes)
    # }

    ''' ---------------------------------------------------------------- '''
    ''' Interface methods that mirror the SA class so call_harmony and   '''
    ''' call_search can use the same driver code as call_siman.          '''
    ''' ---------------------------------------------------------------- '''

    def copy_solution(self, sol):
        """Deep-copy a Solution — mirror of Search.copy_solution for SA-compat."""
        import copy
        return copy.deepcopy(sol)

    def run_search(self, existing_sols=None):
    # {
        """Override the inherited no-op run_search with the real HS loop."""
        import time as _time
        self.start = _time.time()
        existing_memory   = self.screen_solutions(existing_sols)
        generated_memory  = self.initialize_memory(self.max_mem)
        init_memory       = generated_memory + existing_memory
        # De-duplicate by SPECIFICATION, not objective value (see note above).
        unique_memory     = get_unique_spec(init_memory, 0)
        for sol in unique_memory:
            sol.data['is_initial_sol'] = True

        memory_sorted = self.sort_memory(unique_memory)
        memory        = memory_sorted[: self.max_mem]
        self.memory   = memory.copy()

        # Track best before improvisation
        if self.memory:
            self.best_sol = self.copy_solution(self.sort_memory(self.memory)[0])

        self.improvise()

        # Finalise
        improved = self.sort_memory(self.memory.copy())
        if improved:
            self.best_sol = self.copy_solution(improved[0])

        print(f"HS[{self.idnum}]. Search complete")
        logger.info("Search ended at: {}".format(str(_time.ctime())))

        self.report_exploration_summary()

        return improved
    # }

    def close_files(self):
    # {
        # Idempotent + fault-tolerant (reached from __del__/__exit__ too).
        for name in ('results_file', 'progress_file'):
            f = getattr(self, name, None)
            if f is None:
                continue
            try:
                f.close()
            except Exception:
                pass
    # }

    def return_best(self):
    # {
        """Return the best solution found (mirrors SA.return_best)."""
        if self.best_sol is not None:
            return self.best_sol
        if self.memory:
            return self.sort_memory(self.memory)[0]
        return None
    # }
# }

