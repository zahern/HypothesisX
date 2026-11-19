"""Run the LLM-assisted planner on the bundled travel-mode dataset.

This is the zero-configuration demo: no API key is required, the offline
planner infers the roles and builds the experiment.  Set OPENAI_API_KEY,
ANTHROPIC_API_KEY or OLLAMA_HOST to let the LLM planner fill the same plan.
"""

from SearchLibrium import (
    ExperimentAssistant,
    LLMConfig,
    load_travel_mode_data,
)


def main():
    df = load_travel_mode_data()
    exp = ExperimentAssistant(
        df,
        response="choice",
        choice_id="individual",
        ind_id="individual",
        alt_col="mode",
        config=LLMConfig.from_env(),
    )
    print(exp.profile().summary())
    print()
    print(exp.roles().summary())
    print()
    plan = exp.plan(answers={
        "models": ["multinomial"],
        "objectives": [["bic", -1]],
        "p_val": 0.10,
        "allow_random": False,
    })
    print(plan.summary())
    print()
    best = exp.run(plan, ctrl=(60, 0.01, 5, 3), output_dir="sa_runs_llm_demo")
    print(f"BIC={best.get('bic')} model={best.get('model_n')} "
          f"asvars={best.get('asvars')}")
    for issue in exp.diagnose(best):
        print(" ", issue)
        if issue.suggestion:
            print("    ->", issue.suggestion)


if __name__ == "__main__":
    main()
