"""Hardware GNN research algorithms over one existing audited native Gym.

A genuine on-policy episodic REINFORCE-with-value-baseline, PPO-Clip and the
episode-buffered one-step TD actor-critic share the exact same GNN/clock actor. No
surrogate reward, cached HLS measurement, or second compiler/backend.
All observed rewards are independently re-audited against a live Gym case
*before* they may enter any policy optimization buffer.

All method-specific changes occur here, outside compiler/Environment code.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import numpy as np

from ..clock_actions import normalize_clock_period_ns
from .hardware_bottleneck import bottleneck_scores
from .hardware_ppo_math import clipped_joint_objective
from ..reward import hardware_objective_period_or_latency
from .hardware_agent import (
    HardwareActionTape, HardwareGraphTrainer, verify_original_hardware_step,
    _require_torch, torch, Categorical, Beta,
)

EXTENDED_BASELINES = ("gp_ucb", "parzen_local", "elite_mutation")
BASELINE_METHODS = ("random", "local_adaptive", "bayes_linear", *EXTENDED_BASELINES, "bottleneck_coordinate")
NO_CHECKPOINT_METHODS = (*BASELINE_METHODS, "untrained_gnn")
METHODS = ("actor_critic", "reinforce", "ppo", *NO_CHECKPOINT_METHODS)


@dataclass(frozen=True)
class AuditedExperience:
    tape: HardwareActionTape
    reward: float
    qualified: bool
    state_sha256: str


def _discounted_returns(experiences: list[AuditedExperience], gamma: float):
    if not experiences or not 0 <= gamma < 1 or not isfinite(gamma):
        raise ValueError("A nonempty audited episode and finite gamma in [0,1) required")
    results = []
    total = 0.
    for item in reversed(experiences):
        total = float(item.reward) + gamma * total
        results.append(total)
    return torch.tensor(list(reversed(results)), dtype=torch.float32)


class HardwareEpisodicTrainer(HardwareGraphTrainer):
    """Episode-buffered TD actor-critic, REINFORCE or PPO; no unverified updates.

    The same shared model is carried across different network episodes.
    Online feedback is observed and audited each step. Parameters update
    only at the end of an explicitly bounded complete episode.
    """
    def __init__(self, *, algorithm: str, gamma: float = .95,
                 ppo_epochs: int = 3, ppo_clip: float = .2, **kwargs):
        if algorithm not in ("actor_critic", "reinforce", "ppo"):
            raise ValueError("Only the real implemented episodic algorithms are allowed")
        if type(gamma) not in (float, int) or not 0 <= gamma < 1:
            raise ValueError("Explicit finite discount must be in [0,1)")
        if type(ppo_epochs) is not int or not 1 <= ppo_epochs <= 8:
            raise ValueError("PPO epochs must be an integer in [1,8]")
        if type(ppo_clip) not in (float, int) or not .05 <= ppo_clip <= .4:
            raise ValueError("PPO clipping must be in [0.05,0.4]")
        super().__init__(**kwargs)
        self.algorithm = algorithm
        self.gamma = float(gamma)
        self.ppo_epochs = ppo_epochs
        self.ppo_clip = float(ppo_clip)
        self.pending: list[AuditedExperience] = []

    def observe(self, tape: HardwareActionTape, reward: float, *,
                info: dict, env) -> dict:
        if len(self.pending) >= 100:
            raise ValueError("Native training episode exceeded 100 audited steps")
        if not isinstance(tape, HardwareActionTape):
            raise ValueError("A genuine sampled policy tape is required")
        if self.algorithm == "ppo" and (
            tape.observation is None or (
                tape.sampled_clock_fraction is None
                and float(tape.observation["clock_bounds_ns"][0]) !=
                    float(tape.observation["clock_bounds_ns"][1])
            )
        ):
            raise ValueError("PPO requires a sampled clock in search-clock regimes")
        qualified = verify_original_hardware_step(
            tape, reward, info=info, env=env
        )
        item = AuditedExperience(tape, float(reward), qualified, info["state_sha256"])
        self.pending.append(item)
        return {
            "schema": "fpgai-research/hardware-rl-audited-buffer/v1",
            "algorithm": self.algorithm,
            "buffered_steps": len(self.pending),
            "qualified": qualified,
            "native_calls_by_trainer": 0,
            "gradient_updates": self.updates,
            "training_label_from_original_vitis_only": True,
        }

    def _td_targets(self, experiences):
        """One-step TD(0), bootstrapped from the next original pre-action state.

        All tapes use the same frozen episode policy. The final transition
        terminates the finite native-call budget, so its bootstrap is zero.
        Targets are detached; no gradient flows through the next-state value.
        """
        values = torch.stack([item.tape.value.detach() for item in experiences])
        rewards = torch.tensor([item.reward for item in experiences], dtype=torch.float32)
        next_values = torch.cat((values[1:], torch.zeros_like(values[:1])))
        return rewards + self.gamma * next_values

    def _objective(self, experiences, returns):
        logprobs = torch.stack([v.tape.log_probability for v in experiences])
        values = torch.stack([v.tape.value for v in experiences])
        entropy = torch.stack([v.tape.entropy for v in experiences])
        advantage = returns - values.detach()
        actor = -(logprobs * advantage).mean()
        critic = .5 * (values - returns).square().mean()
        predicted = torch.stack([
            self.policy.feasibility_head(
                torch.cat((v.tape.selected_context,
                           v.tape.requested_clock_fraction), dim=-1)
            ).squeeze(-1)
            for v in experiences
        ])
        labels = torch.tensor([float(v.qualified) for v in experiences],
                              dtype=torch.float32)
        feasibility = torch.nn.functional.binary_cross_entropy_with_logits(
            predicted, labels, pos_weight=torch.tensor(8.)
        )
        entropy_loss = -.001 * entropy.mean()
        return actor, critic, entropy_loss, feasibility, 0.

    def _ppo_objective(self, experiences, returns):
        # Fresh policy likelihood for the entire source-admission trace,
        # including rejected source-only draws and the final accepted Vitis
        # candidate. No invented rewards from rejected proposals.
        current_logprobs = []
        values = []
        entropies = []
        feasibility_logits = []
        for item in experiences:
            accepted = item.tape
            macro = accepted.source_macro_prefix_tapes
            if macro and accepted.rejected_proposal_tapes:
                raise ValueError("Macro trajectory already includes all proposal rejections")
            trace = (*macro, *accepted.rejected_proposal_tapes, accepted)
            trace_logprobs = []
            trace_entropies = []
            for attempt in trace:
                if attempt.observation is None:
                    raise ValueError("PPO admission trace lacks its original observation")
                low, high = (float(x) for x in attempt.observation["clock_bounds_ns"])
                if low != high and attempt.sampled_clock_fraction is None:
                    raise ValueError("PPO clock-search trace lacks sampled clock latent")
                logits, value, contexts = self.policy(
                    attempt.observation, with_context=True
                )
                chosen = attempt.source_action_index
                cat = Categorical(logits=logits)
                if low == high:
                    trace_logprobs.append(cat.log_prob(torch.tensor(chosen)))
                    trace_entropies.append(cat.entropy())
                else:
                    params = torch.nn.functional.softplus(
                        self.policy.clock_head(contexts[chosen])
                    ) + 1.01
                    beta = Beta(params[0], params[1])
                    trace_logprobs.append(
                        cat.log_prob(torch.tensor(chosen))
                        + beta.log_prob(attempt.sampled_clock_fraction)
                    )
                    trace_entropies.append(cat.entropy() + beta.entropy())
                # The macro critic baseline must precede ALL sampled edits,
                # not condition on earlier sampled actions. Ordinary PPO
                # retains its original accepted-observation critic.
                if attempt is (trace[0] if macro else accepted):
                    values.append(value)
                if attempt is accepted:
                    feasibility_logits.append(self.policy.feasibility_head(
                        torch.cat((contexts[chosen],
                                   accepted.requested_clock_fraction), dim=-1)
                    ).squeeze(-1))
            current_logprobs.append(torch.stack(trace_logprobs).sum())
            entropies.append(torch.stack(trace_entropies).sum())
        new_lp = torch.stack(current_logprobs)
        old_lp = torch.stack([
            v.tape.log_probability.detach() for v in experiences
        ])
        old_values = torch.stack([
            v.tape.value.detach() for v in experiences
        ])
        advantage = returns - old_values
        actor, clip_fraction = clipped_joint_objective(new_lp,old_lp,advantage,self.ppo_clip)
        critic = .5 * (torch.stack(values) - returns).square().mean()
        entropy_loss = -.001 * torch.stack(entropies).mean()
        labels = torch.tensor([float(v.qualified) for v in experiences])
        feasibility = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.stack(feasibility_logits), labels,
            pos_weight=torch.tensor(8.),
        )
        return actor, critic, entropy_loss, feasibility, clip_fraction

    def finish_episode(self, *, complete: bool = True) -> dict:
        """Update on an entire audited trajectory; never optimize partial runs."""
        if not complete:
            raise ValueError("Interrupted native episode cannot enter episodic policy update")
        if not self.pending:
            raise ValueError("Cannot train an episodic policy without audited native steps")
        episodes = self.pending
        returns = _discounted_returns(episodes, self.gamma)
        targets = self._td_targets(episodes) if self.algorithm == "actor_critic" else returns
        # PPO uses clipped *on-policy* ratios and fresh graph re-evaluation
        # on each epoch, not multiple backward passes through stale tape graphs.
        repeats = self.ppo_epochs if self.algorithm == "ppo" else 1
        epochs = []
        for epoch in range(repeats):
            parts = (self._ppo_objective(episodes, returns)
                     if self.algorithm == "ppo"
                     else self._objective(episodes, targets))
            actor, critic, entropy, feasibility, clipped = parts
            loss = actor + critic + entropy + .2 * feasibility
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite audited episodic RL loss")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(), 5.
            )
            if not bool(torch.isfinite(grad)):
                self.optimizer.zero_grad(set_to_none=True)
                raise ValueError("Nonfinite audited episodic RL gradients")
            self.optimizer.step()
            self.updates += 1
            epochs.append({
                "epoch": epoch + 1,
                "loss": float(loss.detach()),
                "actor_loss": float(actor.detach()),
                "critic_loss": float(critic.detach()),
                "entropy_loss": float(entropy.detach()),
                "supervised_feasibility_loss": float(feasibility.detach()),
                "gradient_norm_before_clip": float(grad.detach()),
                "ppo_clipped_fraction": clipped if self.algorithm == "ppo" else None,
            })
        self.pending = []
        return {
            "schema": "fpgai-research/hardware-rl-episodic-gradient/v1",
            "algorithm": self.algorithm,
            "audited_steps": len(episodes),
            "qualified_steps": sum(v.qualified for v in episodes),
            "observed_return": sum(v.reward for v in episodes),
            "discounted_first_return": float(returns[0]),
            "target_kind": "one_step_td_zero_terminal_bootstrap" if self.algorithm == "actor_critic" else "discounted_monte_carlo_return",
            "gradient_epochs": epochs,
            "total_optimizer_updates": self.updates,
            "original_native_calls_by_optimizer": 0,
            "training_label_from_original_vitis_only": True,
            "source_state_sha256": [v.state_sha256 for v in episodes],
        }


class RandomHardwarePolicy:
    """Policy-neutral real-source baseline, distinct independent NumPy RNG."""
    def __init__(self, *, seed: int = 101):
        if type(seed) is not int or not 0 <= seed <= 2**31:
            raise ValueError("Explicit bounded random baseline seed required")
        self.rng = np.random.default_rng(seed)
        self.updates = 0

    def choose(self, observation: dict):
        allowed = np.flatnonzero(observation["action_mask"])
        if not len(allowed):
            raise ValueError("No source-legal architecture proposals")
        chosen = int(self.rng.choice(allowed))
        low, high = (float(v) for v in observation["clock_bounds_ns"])
        clock = normalize_clock_period_ns(
            float(self.rng.uniform(low, high)), decimals=2
        )
        return chosen, clock


class AdaptiveHardwareSearch(RandomHardwarePolicy):
    """Within-task classical control; never transfers learned weights across tasks.

    Both policies use the same dynamic source menu and native-call budget.
    They model a bounded utility from audited observations for acquisition
    ONLY. The Gym reward and qualification contract are never changed.
    """
    def __init__(self, *, method: str, seed: int = 101):
        super().__init__(seed=seed)
        if method not in BASELINE_METHODS or method == "random":
            raise ValueError("Unknown adaptive search method")
        self.method = method
        self.reset_episode()

    def reset_episode(self):
        self.observations = 0
        self._pending = None
        self._best = None
        self._preferred_field = None
        self._preferred_clock = None
        self._covariance = None
        self._mean = None
        self._archive = []
        self._rejected = set()
        self._last_native_audit = None

    def reject_proposal(self, action):
        """Exclude an already refused proposal until the next native state."""
        self._rejected.add(tuple(action))
        self._pending = None

    @staticmethod
    def _utility(qualified, latency, *, reference_ns=10000.):
        if not qualified:
            if latency is not None:
                raise ValueError("Unqualified design cannot have qualified latency")
            return 0.
        if type(latency) not in (int, float) or not isfinite(latency) or latency <= 0:
            raise ValueError("Qualified native latency must be positive and finite")
        if type(reference_ns) not in (int,float) or not isfinite(reference_ns) or reference_ns<=0:
            raise ValueError("Positive acquisition reference required")
        return 1. + reference_ns / (reference_ns + latency)

    @staticmethod
    def _features(observation, index, clock):
        action = np.asarray(observation["action_features"][index], dtype=np.float64)
        target = int(observation["action_target_node"][index])
        nodes = np.asarray(observation["nodes"], dtype=np.float64)
        node = nodes[target] if target >= 0 else np.zeros(nodes.shape[1])
        global_features = np.asarray(observation["global"], dtype=np.float64)
        # Bounded source features: semantic edit + target mapping + current
        # context + canonical clock and edit/clock interactions. No HLS proxy.
        c = float(clock) / 32.
        x = np.concatenate(([1., c, c*c], action, node, global_features,
                            action[5:13] * c))
        if not np.all(np.isfinite(x)):
            raise ValueError("Nonfinite source search features")
        return np.clip(x, -10., 10.)

    @staticmethod
    def _rbf(left, right):
        # Use fixed, preregistered source-feature metric and unit signal variance.
        # This is an acquisition model, never a native latency or reward source.
        left = np.asarray(left, dtype=np.float64)
        right = np.asarray(right, dtype=np.float64)
        distance = np.mean((left[:, None, :] - right[None, :, :])**2, axis=-1)
        return np.exp(-distance / (2 * .5**2))

    def _pool(self, observation, allowed, low, high):
        pool = []
        seen = set()
        for index in allowed:
            for _ in range(1 if high == low else 4):
                clock = normalize_clock_period_ns(
                    float(self.rng.uniform(low, high)), decimals=2)
                proposal = (int(index), clock)
                if proposal not in self._rejected and proposal not in seen:
                    seen.add(proposal)
                    pool.append(proposal)
        if not pool:
            raise RuntimeError("No untried source proposal in bounded classical search pool")
        return pool

    def _acquisition(self, matrix):
        x = np.stack([record[0] for record in self._archive])
        y = np.asarray([record[1] for record in self._archive])
        if self.method == "gp_ucb":
            kernel = self._rbf(x, x) + .1 * np.eye(len(x))
            chol = np.linalg.cholesky(kernel)
            cross = self._rbf(x, matrix)
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y - .5))
            projection = np.linalg.solve(chol, cross)
            mean = .5 + cross.T @ alpha
            variance = np.maximum(0., 1. - np.sum(projection**2, axis=0))
            return mean + 1.5 * np.sqrt(variance)
        if self.method == "parzen_local":
            # TPE-style good/bad conditional feature densities. A symmetric
            # 0.05 prior floor prevents zero-density division. Not Optuna TPE.
            order = np.argsort(-y, kind="stable")
            cut = max(1, int(np.ceil(.25*len(y))))
            if cut >= len(y) or np.ptp(y) == 0:
                return self.rng.random(len(matrix))
            good = self._rbf(matrix, x[order[:cut]]).mean(axis=1)
            bad = self._rbf(matrix, x[order[cut:]]).mean(axis=1)
            return np.log(.05+good) - np.log(.05+bad)
        if self.method == "elite_mutation":
            # Maintain an elite population of observed *proposal contexts*,
            # not fabricated independently evaluated complete architectures.
            # Select an elite and mutate its edit/clock neighborhood through
            # the real current-state action catalog.
            elite = np.argsort(-y, kind="stable")[:min(4, len(y))]
            parent = int(self.rng.choice(elite))
            return self._rbf(matrix, x[parent:parent+1])[:, 0] + .1*self.rng.random(len(matrix))
        raise ValueError("Unknown acquisition method")

    def choose(self, observation):
        allowed = np.flatnonzero(observation["action_mask"])
        if not len(allowed):
            raise ValueError("No source-legal architecture proposals")
        low, high = map(float, observation["clock_bounds_ns"])
        features = observation["action_features"]
        pool = self._pool(observation, allowed, low, high)
        if self.method == "bottleneck_coordinate":
            if self._last_native_audit is None or self.rng.random() < .25:
                chosen, clock = pool[int(self.rng.integers(len(pool)))]
            else:
                scores = bottleneck_scores(observation, pool, self._last_native_audit)
                best = np.flatnonzero(scores == scores.max())
                chosen, clock = pool[int(self.rng.choice(best))]
        elif self.method == "local_adaptive":
            if self._best is None or self.rng.random() < .25:
                chosen, clock = pool[int(self.rng.integers(len(pool)))]
            else:
                preferred = [p for p in pool if
                             tuple(features[p[0]][0:4]) + tuple(features[p[0]][5:13])
                             == self._preferred_field]
                chosen, clock = (preferred or pool)[int(self.rng.integers(len(preferred or pool)))]
                proposed = normalize_clock_period_ns(
                    float(np.clip(self.rng.normal(self._preferred_clock,
                                                 (high-low)/8), low, high)),
                    decimals=2)
                if (chosen, proposed) not in self._rejected:
                    clock = proposed
        elif self.observations < 2 or (self.method == "elite_mutation" and self.rng.random() < .25):
            chosen, clock = pool[int(self.rng.integers(len(pool)))]
        else:
            matrix = np.stack([self._features(observation, i, c) for i, c in pool])
            if self.method == "bayes_linear":
                weights = self.rng.multivariate_normal(
                    self._mean, self._covariance, check_valid="raise")
                acquisition = matrix @ weights
            else:
                acquisition = self._acquisition(matrix)
            if not np.all(np.isfinite(acquisition)):
                raise ValueError("Nonfinite classical acquisition")
            chosen, clock = pool[int(np.argmax(acquisition))]
        x = self._features(observation, chosen, clock)
        field = tuple(features[chosen][0:4]) + tuple(features[chosen][5:13])
        self._pending = ((chosen, clock), x, field)
        return chosen, clock

    def observe_native(self, action, reward, *, info, env):
        """Learn only after independent replay of the matching original case."""
        from types import SimpleNamespace
        if self._pending is None or tuple(action) != self._pending[0]:
            raise ValueError("Adaptive search must observe its exact accepted proposal")
        if not env.history or env.history[-1]["clock_ns"] != action[1]:
            raise ValueError("Adaptive search original clock mismatch")
        qualified = verify_original_hardware_step(
            SimpleNamespace(source_action_index=action[0]), reward, info=info, env=env)
        audit = info["original_vitis_audit"]
        mode = getattr(env, "reward_mode", "best_improvement")
        latency = hardware_objective_period_or_latency(mode, qualified=qualified,
            evaluated_latency_ns=audit["hls_estimated_latency_ns"], evaluated_clock_ns=audit.get("requested_clock_ns"))
        utility = self._utility(qualified, latency, reference_ns=env.reward_reference_ns if mode=="dense_frequency" else 10000.)
        _, x, field = self._pending
        if self.method == "bayes_linear":
            if self._mean is None:
                self._mean = np.zeros(len(x), dtype=np.float64)
                self._covariance = np.eye(len(x), dtype=np.float64)
            # Exact rank-one Gaussian posterior update with unit noise.
            v = self._covariance @ x
            gain = v / (1. + x @ v)
            self._mean += gain * (utility - x @ self._mean)
            self._covariance -= np.outer(gain, v)
            self._covariance = (self._covariance + self._covariance.T) / 2.
        if qualified and (self._best is None or latency < self._best):
            self._best = latency
            self._preferred_field = field
            self._preferred_clock = action[1]
        if self.method == "bottleneck_coordinate":
            from copy import deepcopy
            self._last_native_audit = deepcopy(info["original_vitis_audit"])
        self._archive.append((x.copy(), utility))
        self.observations += 1
        self._pending = None
        self._rejected.clear()


def create_hardware_method(method: str, *, seed: int = 101,
                           hidden: int = 64, ppo_epochs: int = 3,
                           ppo_clip: float = .2,
                           message_passing: bool = True,
                           use_trial_history: bool = True, use_contract_features: bool = True):
    """Explicit native-policy registry with no plugin loading or fake policies."""
    if method not in METHODS:
        raise ValueError(f"Unsupported hardware RL method: {method!r}")
    if method == "random":
        return RandomHardwarePolicy(seed=seed)
    if method in BASELINE_METHODS:
        return AdaptiveHardwareSearch(method=method, seed=seed)
    _require_torch()
    common = dict(
        seed=seed, hidden=hidden,
        message_passing=message_passing, use_trial_history=use_trial_history,
        use_contract_features=use_contract_features,
    )
    if method == "untrained_gnn":
        return HardwareGraphTrainer(**common)
    return HardwareEpisodicTrainer(
        algorithm=method, ppo_epochs=ppo_epochs, ppo_clip=ppo_clip,
        **common,
    )
