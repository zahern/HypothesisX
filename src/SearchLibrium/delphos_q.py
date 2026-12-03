"""DeepSet-Q policy for :mod:`SearchLibrium.delphos` (the papers' learner).

The Delphos papers learn a specification *policy* with a DeepSet-Q network:
each modelling term is embedded by a shared network ``phi(.)``, the term
embeddings are pooled into a fixed-length representation of the specification,
that representation is combined with a dataset-specific *context vector* (which
attributes, transformations, tastes, covariates and distributions the task
offers), and a Q-head scores the available modelling actions.  Because the
state representation is a set, one policy can be trained across datasets whose
variables differ, and then applied to an unseen dataset without retraining.

This module implements that learner on top of the environment in
:mod:`SearchLibrium.delphos`, in JAX (a hard dependency of SearchLibrium), with
no other new dependency.  Two deliberate differences from the published
network, both forced by the wider SearchLibrium action space:

* **Bilinear action scoring.**  The papers fix the output dimension to the
  number of modelling decisions.  Our actions are built per state (feasible
  ``add`` targets, ``change`` targets for the current terms, and ``terminate``),
  so an action is scored by embedding its target term and taking the inner
  product with the state representation.  That keeps the network valid for a
  dynamic, masked action list and for random parameters, which the papers do
  not search over.
* **Monte-Carlo returns.**  Episodes are short (a handful of decisions) and the
  environment returns one terminal reward, so returns are discounted backwards
  through the episode rather than bootstrapped with a target network.  The
  replay buffer, epsilon-greedy schedule and Adam updates follow the papers.

Example
-------
>>> from SearchLibrium import load_travel_mode_data, load_swiss_metro_data
>>> from SearchLibrium.delphos import SpecEnvironment
>>> from SearchLibrium.delphos_q import DeepSetQPolicy, MultiTaskDelphos
>>> task_a = SpecEnvironment(load_travel_mode_data(), ["wait", "gcost"], ["income"],
...                          alternatives=["air", "train", "bus", "car"], base_alt="car")
>>> task_b = SpecEnvironment(load_swiss_metro_data(), ["time", "cost"], ["income"],
...                          alternatives=["train", "sm", "car"], base_alt="car")
>>> trainer = MultiTaskDelphos([task_a, task_b], max_terms=4)
>>> journals = trainer.fit(episodes_per_task=25)
>>> trainer.evaluate(task_b, episodes=2)[0].best() is not None
True
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

import jax
import jax.numpy as jnp

try:  # pragma: no cover - package import
    from .delphos import DelphosSearch, SpecEnvironment, SpecEstimate, SpecJournal
    from .spec_grammar import Term
except ImportError:  # pragma: no cover - flat import when run from source
    from delphos import DelphosSearch, SpecEnvironment, SpecEstimate, SpecJournal
    from spec_grammar import Term

__all__ = [
    "DomainCatalogue",
    "Task",
    "DeepSetQPolicy",
    "BoundQPolicy",
    "MultiTaskDelphos",
]

NONE = "<none>"
_TERM_FIELDS = 5  # attribute, transform, taste, interaction, distribution


# ---------------------------------------------------------------------------
# shared vocabulary across datasets
# ---------------------------------------------------------------------------
class DomainCatalogue:
    """The union vocabulary the policy embeds terms against.

    Each environment maps its own column names onto catalogue labels through a
    ``groups`` mapping, which is how variables that capture the same construct
    ("wait", "time", "travel time") share one embedding row across datasets.
    Names without an explicit mapping stand for themselves.
    """

    def __init__(
        self,
        attributes: Iterable[str],
        covariates: Iterable[str] = (),
        transformations: Sequence[str] = ("linear", "log", "boxcox"),
        tastes: Sequence[str] = ("generic", "specific"),
        distributions: Sequence[str] = ("fixed", "n", "ln", "tn", "u", "t"),
    ) -> None:
        self.attributes = [NONE] + _unique(attributes)
        self.covariates = [NONE] + _unique(covariates)
        self.transformations = list(transformations)
        self.tastes = list(tastes)
        self.distributions = list(distributions)
        self.attr_index = {v: i for i, v in enumerate(self.attributes)}
        self.cov_index = {v: i for i, v in enumerate(self.covariates)}
        self.tr_index = {v: i for i, v in enumerate(self.transformations)}
        self.taste_index = {v: i for i, v in enumerate(self.tastes)}
        self.dist_index = {v: i for i, v in enumerate(self.distributions)}
        self.sizes = (
            len(self.attributes),
            len(self.transformations),
            len(self.tastes),
            len(self.covariates),
            len(self.distributions),
        )

    @classmethod
    def from_environments(
        cls,
        envs: Sequence[SpecEnvironment],
        attribute_groups: Mapping[int, Mapping[str, str]] | None = None,
        **kwargs,
    ) -> "DomainCatalogue":
        """Build the vocabulary from the modelling spaces of several tasks."""
        attribute_groups = attribute_groups or {}
        attributes: list[str] = []
        covariates: list[str] = []
        transformations: list[str] = []
        tastes: list[str] = []
        distributions: list[str] = []
        for i, env in enumerate(envs):
            groups = attribute_groups.get(i, {})
            attributes += [groups.get(v, v) for v in env.space.attributes]
            covariates += [groups.get(v, v) for v in env.space.covariates]
            covariates += list(env.alternatives)
            transformations += list(env.space.transformations)
            tastes += list(env.space.tastes)
            distributions += [
                "fixed" if d is None else d for d in env.space.distributions
            ]
        defaults = dict(
            transformations=_unique(transformations),
            tastes=_unique(tastes),
            distributions=_unique(distributions),
        )
        defaults.update(kwargs)
        return cls(attributes, covariates, **defaults)

    def context_size(self) -> int:
        return (
            len(self.attributes) - 1
            + len(self.transformations)
            + len(self.tastes)
            + len(self.covariates) - 1
            + len(self.distributions)
            + 2
        )

    def term_vector(self, term: Term, groups: Mapping[str, str]) -> np.ndarray:
        attr = groups.get(term.variable, term.variable)
        cov = NONE
        if term.interaction is not None:
            cov = groups.get(term.interaction, term.interaction)
        dist = "fixed" if term.distribution is None else term.distribution
        return np.array(
            [
                self.attr_index.get(attr, 0),
                self.tr_index.get(term.transform, 0),
                self.taste_index.get(term.taste, 0),
                self.cov_index.get(cov, 0),
                self.dist_index.get(dist, 0),
            ],
            dtype=np.int32,
        )


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


# ---------------------------------------------------------------------------
# one dataset in the multitask setting
# ---------------------------------------------------------------------------
@dataclass
class Task:
    """An environment plus its mapping onto the shared catalogue."""

    env: SpecEnvironment
    groups: Mapping[str, str] = field(default_factory=dict)
    label: str = ""

    def context(self, catalogue: DomainCatalogue) -> np.ndarray:
        """Availability vector: what this dataset's catalogue offers."""
        flags: list[float] = []
        have_attr = {self.groups.get(v, v) for v in self.env.space.attributes}
        have_cov = {self.groups.get(v, v) for v in self.env.space.covariates}
        have_cov |= set(self.env.alternatives)
        flags += [1.0 if a in have_attr else 0.0 for a in catalogue.attributes[1:]]
        flags += [
            1.0 if t in self.env.space.transformations else 0.0
            for t in catalogue.transformations
        ]
        flags += [
            1.0 if t in self.env.space.tastes else 0.0
            for t in catalogue.tastes
        ]
        flags += [1.0 if c in have_cov else 0.0 for c in catalogue.covariates[1:]]
        offered = {"fixed" if d is None else d for d in self.env.space.distributions}
        flags += [
            1.0 if d in offered else 0.0 for d in catalogue.distributions
        ]
        flags += [
            len(self.env.alternatives) / 10.0,
            float(np.log10(max(self.env.n_obs, 2))) / 4.0,
        ]
        return np.asarray(flags, dtype=np.float32)


# ---------------------------------------------------------------------------
# the network
# ---------------------------------------------------------------------------
def _init_params(catalogue: DomainCatalogue, emb: int, hidden: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ctx = catalogue.context_size()

    def glorot(shape, scale=1.0):
        lim = scale * np.sqrt(6.0 / (shape[0] + shape[1]))
        return (rng.uniform(-lim, lim, size=shape)).astype(np.float32)

    na, nt, ng, nv, nd = catalogue.sizes
    return {
        "attr": glorot((na, emb)),
        "tr": glorot((nt, emb)),
        "taste": glorot((ng, emb)),
        "cov": glorot((nv, emb)),
        "dist": glorot((nd, emb)),
        "phi1": glorot((5 * emb, hidden)),
        "phi_b1": np.zeros(hidden, np.float32),
        "phi2": glorot((hidden, emb)),
        "phi_b2": np.zeros(emb, np.float32),
        "null": np.zeros(emb, np.float32),
        "state1": glorot((emb + ctx, hidden)),
        "state_b1": np.zeros(hidden, np.float32),
        "act": glorot((emb, hidden)),
        "act_b1": np.zeros(hidden, np.float32),
        "type": glorot((3, emb)),
        "out": np.ones(1, np.float32),
    }


def _term_embed(params: dict, vectors: jnp.ndarray) -> jnp.ndarray:
    """``phi``: (..., 5) index vectors -> (..., emb) term embeddings."""
    x = jnp.concatenate(
        [
            params["attr"][vectors[..., 0]],
            params["tr"][vectors[..., 1]],
            params["taste"][vectors[..., 2]],
            params["cov"][vectors[..., 3]],
            params["dist"][vectors[..., 4]],
        ],
        axis=-1,
    )
    h = jax.nn.tanh(x @ params["phi1"] + params["phi_b1"])
    return h @ params["phi2"] + params["phi_b2"]


def _q(params: dict, state_vec, state_mask, action_vec, action_type, context):
    """Bilinear DeepSet-Q: pooled specification x action embedding."""
    emb = _term_embed(params, state_vec)                     # (B, T, E)
    mask = state_mask[..., None]                             # (B, T, 1)
    pooled = (emb * mask).sum(axis=1) / jnp.maximum(mask.sum(axis=1), 1.0)
    empty = state_mask.sum(axis=1) <= 0.0
    pooled = jnp.where(empty[:, None], params["null"], pooled)

    z = jnp.concatenate([pooled, context], axis=-1)
    s = jax.nn.tanh(z @ params["state1"] + params["state_b1"])

    a = _term_embed(params, action_vec) + params["type"][action_type]
    a = jax.nn.tanh(a @ params["act"] + params["act_b1"])
    return (s * a).sum(axis=-1) * params["out"][0]


def _loss(params, batch) -> jnp.ndarray:
    pred = _q(
        params,
        batch["state_vec"],
        batch["state_mask"],
        batch["action_vec"],
        batch["action_type"],
        batch["context"],
    )
    return jnp.mean((pred - batch["target"]) ** 2)


class DeepSetQPolicy:
    """DeepSet-Q learner shared across tasks (see the module docstring).

    Parameters
    ----------
    catalogue
        Shared vocabulary produced by :meth:`DomainCatalogue.from_environments`
        or built by hand.
    emb, hidden
        Term-embedding width and hidden width.
    learning_rate, gamma, epsilon, min_epsilon, decay
        Optimiser and exploration settings.  Adam is implemented here because
        SearchLibrium does not depend on optax.
    """

    def __init__(
        self,
        catalogue: DomainCatalogue,
        *,
        emb: int = 8,
        hidden: int = 64,
        learning_rate: float = 5e-3,
        gamma: float = 0.9,
        epsilon: float = 0.3,
        min_epsilon: float = 0.02,
        decay: float = 0.995,
        seed: int = 0,
    ) -> None:
        self.catalogue = catalogue
        self.emb = int(emb)
        self.hidden = int(hidden)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.min_epsilon = float(min_epsilon)
        self.decay = float(decay)
        self.learning_rate = float(learning_rate)
        self.rng = np.random.default_rng(seed)
        self.params = _init_params(catalogue, self.emb, self.hidden, seed)
        self._m = jax.tree_util.tree_map(jnp.zeros_like, self.params)
        self._v = jax.tree_util.tree_map(jnp.zeros_like, self.params)
        self._step = 0
        self.history: list[float] = []
        self._grad = jax.jit(jax.grad(_loss))
        self._q_jit = jax.jit(_q)

    # -- batching ----------------------------------------------------------
    def _batch(self, rows: Sequence[tuple]) -> dict:
        """Stack replay rows into padded arrays for one update."""
        max_terms = max(len(r["state"]) for r in rows) or 1
        n = len(rows)
        state_vec = np.zeros((n, max_terms, _TERM_FIELDS), np.int32)
        state_mask = np.zeros((n, max_terms), np.float32)
        for i, row in enumerate(rows):
            for j, vec in enumerate(row["state"]):
                state_vec[i, j] = vec
                state_mask[i, j] = 1.0
        return {
            "state_vec": jnp.asarray(state_vec),
            "state_mask": jnp.asarray(state_mask),
            "action_vec": jnp.asarray(np.stack([r["action"] for r in rows])),
            "action_type": jnp.asarray(
                np.array([r["type"] for r in rows], np.int32)
            ),
            "context": jnp.asarray(np.stack([r["context"] for r in rows])),
            "target": jnp.asarray(
                np.array([r["target"] for r in rows], np.float32)
            ),
        }

    # -- acting ------------------------------------------------------------
    def q_values(
        self,
        task: Task,
        state: Sequence[Term],
        actions: Sequence[tuple],
    ) -> np.ndarray:
        """Q for every action offered in ``state`` (the mask is already applied)."""
        state_vec, state_mask = self._state_arrays(task, state)
        action_vec = np.stack([self._action_term(task, a) for a in actions])
        action_type = np.array([_action_type(a) for a in actions], np.int32)
        ctx = task.context(self.catalogue)[None, :]
        return np.asarray(
            self._q_jit(
                self.params,
                jnp.asarray(state_vec)[None, ...],
                jnp.asarray(state_mask)[None, ...],
                jnp.asarray(action_vec),
                jnp.asarray(action_type),
                jnp.asarray(ctx),
            )
        )

    def choose(
        self,
        task: Task,
        state: Sequence[Term],
        actions: Sequence[tuple],
    ) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(actions)))
        return int(np.argmax(self.q_values(task, state, actions)))

    # -- learning ----------------------------------------------------------
    def update(self, rows: Sequence[tuple], repeat: int = 1) -> float:
        """Adam steps on a set of replay rows; returns the mean squared error."""
        if not rows:
            return float("nan")
        batch = self._batch(rows)
        loss = float(_loss(self.params, batch))
        for _ in range(int(repeat)):
            grads = self._grad(self.params, batch)
            self._step += 1
            self._m = jax.tree_util.tree_map(
                lambda m, g: 0.9 * m + 0.1 * g, self._m, grads
            )
            self._v = jax.tree_util.tree_map(
                lambda v, g: 0.999 * v + 0.001 * g * g, self._v, grads
            )
            mhat = jax.tree_util.tree_map(
                lambda m: m / (1.0 - 0.9 ** self._step), self._m
            )
            vhat = jax.tree_util.tree_map(
                lambda v: v / (1.0 - 0.999 ** self._step), self._v
            )
            self.params = jax.tree_util.tree_map(
                lambda p, m, v: p
                - self.learning_rate * m / (jnp.sqrt(v) + 1e-8),
                self.params, mhat, vhat,
            )
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay)
        self.history.append(loss)
        return loss

    # -- encoding ----------------------------------------------------------
    def _state_arrays(self, task: Task, state: Sequence[Term]):
        n = max(len(state), 1)
        vec = np.zeros((n, _TERM_FIELDS), np.int32)
        mask = np.zeros(n, np.float32)
        for j, term in enumerate(state):
            vec[j] = self.catalogue.term_vector(term, task.groups)
            mask[j] = 1.0
        return vec, mask

    def _action_term(self, task: Task, action: tuple) -> np.ndarray:
        if action[0] == "terminate":
            return np.zeros(_TERM_FIELDS, np.int32)
        target = action[1] if action[0] == "add" else action[2]
        return self.catalogue.term_vector(target, task.groups)

    def rows_for_episode(
        self, task: Task, trajectory: Sequence[tuple], reward: float
    ) -> list[dict]:
        """Discounted Monte-Carlo targets for one episode."""
        rows = []
        n = len(trajectory)
        ctx = task.context(self.catalogue)
        for t, (state, action) in enumerate(trajectory):
            state_vec, _ = self._state_arrays(task, state)
            rows.append(
                {
                    "state": list(state_vec),
                    "action": self._action_term(task, action),
                    "type": _action_type(action),
                    "context": ctx,
                    "target": (self.gamma ** (n - 1 - t)) * float(reward),
                }
            )
        return rows


def _action_type(action: tuple) -> int:
    return {"add": 0, "change": 1}.get(action[0], 2)


class BoundQPolicy:
    """A policy pinned to one task, so ``DelphosSearch`` can drive it.

    ``DelphosSearch`` expects ``choose(state, actions, space)`` and
    ``learn(trajectory, reward, space)``; this adapter adds the task's
    catalogue mapping and stores the produced rows in the shared replay buffer.
    """

    def __init__(
        self,
        policy: DeepSetQPolicy,
        task: Task,
        buffer: list[dict] | None = None,
        batch_size: int = 8,
    ) -> None:
        self.policy = policy
        self.task = task
        self.buffer = buffer if buffer is not None else []
        self.batch_size = int(batch_size)

    def choose(self, state, actions, space=None) -> int:
        return self.policy.choose(self.task, state, actions)

    def learn(self, trajectory, reward: float, space=None) -> None:
        rows = self.policy.rows_for_episode(self.task, trajectory, reward)
        self.buffer.extend(rows)
        if len(self.buffer) >= self.batch_size:
            self.policy.update(self.buffer[-self.batch_size:])


# ---------------------------------------------------------------------------
# multitask training driver
# ---------------------------------------------------------------------------
class MultiTaskDelphos:
    """Train one DeepSet-Q policy across several datasets, then transfer it."""

    def __init__(
        self,
        envs: Sequence[SpecEnvironment],
        *,
        attribute_groups: Mapping[int, Mapping[str, str]] | None = None,
        catalogue: DomainCatalogue | None = None,
        policy: DeepSetQPolicy | None = None,
        max_terms: int = 8,
        max_steps: int = 12,
        batch_size: int = 8,
        updates_per_episode: int = 1,
        seed: int = 0,
    ) -> None:
        self.envs = list(envs)
        self.tasks = [
            Task(env, (attribute_groups or {}).get(i, {}), label=f"task{i}")
            for i, env in enumerate(self.envs)
        ]
        self.catalogue = catalogue or DomainCatalogue.from_environments(
            self.envs, attribute_groups
        )
        self.policy = policy or DeepSetQPolicy(self.catalogue, seed=seed)
        self.max_terms = int(max_terms)
        self.max_steps = int(max_steps)
        self.batch_size = int(batch_size)
        self.updates_per_episode = int(updates_per_episode)
        self.buffer: list[dict] = []
        self.journals: dict[int, SpecJournal] = {
            i: SpecJournal() for i in range(len(self.tasks))
        }

    # -- one episode -------------------------------------------------------
    def _episode(self, task: Task) -> tuple[list[Term], list[tuple]]:
        # Every episode starts from the environment's structural terms, not
        # from the empty specification.
        state: list[Term] = list(task.env.structural_terms)
        trajectory: list[tuple] = []
        for _ in range(self.max_steps):
            actions = task.env.actions(state)
            if len(state) >= self.max_terms:
                actions = [a for a in actions if a[0] != "add"]
            if not actions:
                break
            idx = self.policy.choose(task, state, actions)
            action = actions[min(idx, len(actions) - 1)]
            trajectory.append((list(state), action))
            if action[0] == "terminate":
                break
            if len(state) >= self.max_terms:
                trajectory.append((list(state), ("terminate",)))
                break
            state = task.env.apply(state, action)
            if len(state) >= self.max_terms:
                trajectory.append((list(state), ("terminate",)))
                break
        return state, trajectory

    def _train_episode(self, i: int) -> SpecEstimate:
        task = self.tasks[i]
        state, trajectory = self._episode(task)
        est = task.env.estimate(state)
        self.journals[i].add(est)
        rows = self.policy.rows_for_episode(task, trajectory, est.reward)
        self.buffer.extend(rows)
        if len(self.buffer) >= self.batch_size:
            batch = self.buffer[-(self.batch_size * 4):]
            self.policy.update(batch, repeat=self.updates_per_episode)
        return est

    # -- public API --------------------------------------------------------
    def fit(
        self,
        episodes_per_task: int = 20,
        *,
        order: str = "round_robin",
        verbose: bool = False,
    ) -> dict[int, SpecJournal]:
        """Train across all tasks; returns one journal per task."""
        episodes_per_task = int(episodes_per_task)
        if order == "round_robin":
            schedule = [
                i
                for _ in range(episodes_per_task)
                for i in range(len(self.tasks))
            ]
        elif order == "random":
            schedule = [
                int(self.policy.rng.integers(len(self.tasks)))
                for _ in range(episodes_per_task * len(self.tasks))
            ]
        else:
            raise ValueError(f"unknown order {order!r}")
        for n, i in enumerate(schedule):
            est = self._train_episode(i)
            if verbose and n % len(self.tasks) == 0:
                print(f"[{self.tasks[i].label}] {est.describe()}")
        return self.journals

    def evaluate(
        self, env: SpecEnvironment, episodes: int = 1, *, greedy: bool = True
    ) -> dict[int, SpecJournal]:
        """Apply the trained policy to a (possibly unseen) dataset."""
        task = Task(env, groups={}, label="eval")
        epsilon = self.policy.epsilon
        if greedy:
            self.policy.epsilon = 0.0
        journal = SpecJournal()
        try:
            for _ in range(int(episodes)):
                state, _ = self._episode(task)
                journal.add(task.env.estimate(state))
        finally:
            self.policy.epsilon = epsilon
        return {0: journal}
