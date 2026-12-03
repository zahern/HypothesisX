"""Small regression tests for Search helpers that do not need a full fit."""
from SearchLibrium.search import Search, sort_solutions


def _search_with(history):
    search = Search.__new__(Search)
    search.all_estimated_solutions = list(history)
    return search


def test_already_generated_scans_past_the_first_solution():
    first = {"asvars": ["a"], "randvars": {}}
    second = {"asvars": ["b"], "randvars": {}}
    search = _search_with([first, second])

    assert search.already_generated({"asvars": ["b"], "randvars": {}})
    assert search.already_generated({"asvars": ["a"], "randvars": {}})
    assert not search.already_generated({"asvars": ["c"], "randvars": {}})


def test_already_generated_handles_none_entries():
    search = _search_with([{"asvars": ["a"], "randvars": None}])

    assert search.already_generated({"asvars": ["a"], "randvars": None})
    assert not search.already_generated({"asvars": ["a"], "randvars": {"x": "n"}})


def test_find_best_sol_maximises_normalised_multiobjective_score():
    class _Param:
        def crit(self, i):
            return ["bic", "mae"][i]

        def sign_crit(self, i):
            return -1

    search = Search.__new__(Search)
    search.nb_crit = 2
    search.param = _Param()
    worst = {"bic": 100.0, "mae": 0.5}
    middle = {"bic": 80.0, "mae": 0.2}
    best = {"bic": 10.0, "mae": 0.05}

    assert search.find_best_sol([worst, middle, best]) is best


def test_sort_solutions_keeps_high_crowding_distance_first():
    fronts = {"Rank 1": [0, 1, 2]}
    crowd = {0: 0.1, 1: float("inf"), 2: 0.5}
    solutions = ["worst", "boundary", "middle"]

    assert sort_solutions(fronts, crowd, solutions) == [
        "boundary", "middle", "worst"]


def test_setup_signature_includes_latent_class_and_heterogeneity_state():
    class _Param:
        nests = None
        lambdas = None

    search = Search.__new__(Search)
    search.param = _Param()
    base = {"asvars": ["x"], "isvars": [], "bcvars": [], "corvars": [],
            "randvars": {"x": "n"}}
    one = dict(base, class_params_spec=[["x"]], member_params_spec=None,
               randvars_het_mean={}, randvars_het_var={})
    two = dict(base, class_params_spec=[["x"], ["x"]],
               member_params_spec=None, randvars_het_mean={},
               randvars_het_var={})
    three = dict(base, class_params_spec=[["x"]], member_params_spec=None,
                 randvars_het_mean={"x": ["income"]}, randvars_het_var={})

    assert search.setup_signature(one) != search.setup_signature(two)
    assert search.setup_signature(one) != search.setup_signature(three)


def test_get_kpi_reads_loglik_not_a_missing_loglikelihood():
    class _Model:
        mae = 0.25
        loglik = -12.5
        bic = 30.0
        aic = 29.0

    search = Search.__new__(Search)
    assert search.get_kpi("LL", _Model()) == -12.5
    assert search.get_kpi("MAE", _Model()) == 0.25
