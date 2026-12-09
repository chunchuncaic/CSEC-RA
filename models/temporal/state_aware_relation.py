import torch
from torch import nn


def mlp(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.GELU(),
        nn.Linear(128, output_dim),
    )


class StateAwareRelationCell(nn.Module):
    STATES = ("Stable", "Evolving", "Occluded", "Terminated")

    def __init__(
        self,
        x_dim=256,
        pair_dim=256,
        predicate_dim=64,
        num_predicates=26,
        embedding_dim=32,
        epsilon_occluded=0.05,
        minimum_decay=0.2,
    ):
        super().__init__()
        if not 0 < epsilon_occluded < 1:
            raise ValueError("epsilon_occluded必须在(0,1)")
        if not 0 < minimum_decay < 1:
            raise ValueError("minimum_decay必须在(0,1)")

        self.pair_dim = pair_dim
        self.predicate_dim = predicate_dim
        self.num_predicates = num_predicates
        self.epsilon_occluded = epsilon_occluded
        self.minimum_decay = minimum_decay

        # --- M2: prior logit adjustment (Menon et al., ICLR 2021) ---
        # logits <- logits - tau * log(pi_c)
        # Under the With-Constraint protocol the evaluator runs a 26-way
        # argmax per pair, so a head-class prior makes tail predicates
        # mathematically unable to win. tau=0 disables this (exact legacy
        # behaviour), which keeps the ablation clean.
        self.register_buffer(
            "prior_log", torch.zeros(num_predicates)
        )
        self.tau = 0.0

        self.predicate_embedding = nn.Embedding(
            num_predicates, embedding_dim
        )

        evidence_dim = x_dim + pair_dim + predicate_dim + embedding_dim

        self.state_predictor = mlp(evidence_dim + 2, 4)
        self.candidate_generator = mlp(evidence_dim, predicate_dim)
        self.gate_generator = mlp(
            evidence_dim + 2, 4 * predicate_dim
        )

        self.shared_gru = nn.GRUCell(x_dim, pair_dim)
        self.prediction_head = mlp(evidence_dim, 1)

        # New pair单独初始化，不假装已经存在历史状态。
        self.initialize_pair = mlp(x_dim, pair_dim)
        self.initialize_predicate = mlp(
            x_dim + embedding_dim, predicate_dim
        )

    def _join(self, x, m, q):
        batch = x.shape[0]
        embeddings = self.predicate_embedding.weight.unsqueeze(0).expand(
            batch, -1, -1
        )
        return torch.cat([
            x[:, None, :].expand(-1, self.num_predicates, -1),
            m[:, None, :].expand(-1, self.num_predicates, -1),
            q,
            embeddings,
        ], dim=-1)

    def set_prior(self, prior_probability, tau):
        """Install the training-set predicate prior used by M2.

        prior_probability: length-C tensor/array of p(y=c), need not be
            normalised to 1 but must be positive.
        tau: strength; 0 restores the un-adjusted model exactly.
        """
        prior = torch.as_tensor(
            prior_probability, dtype=self.prior_log.dtype,
            device=self.prior_log.device,
        )
        if prior.numel() != self.num_predicates:
            raise ValueError(
                "先验长度必须为%d，收到%d"
                % (self.num_predicates, prior.numel())
            )
        self.prior_log = torch.log(prior.clamp_min(1e-8))
        self.tau = float(tau)

    def predict(self, x, m, q):
        logits = self.prediction_head(self._join(x, m, q)).squeeze(-1)
        if self.tau > 0:
            logits = logits - self.tau * self.prior_log
        return logits

    def initialize(self, x):
        batch = x.shape[0]
        embeddings = self.predicate_embedding.weight.unsqueeze(0).expand(
            batch, -1, -1
        )
        q_input = torch.cat([
            x[:, None, :].expand(-1, self.num_predicates, -1),
            embeddings,
        ], dim=-1)

        m = torch.tanh(self.initialize_pair(x))
        q = torch.tanh(self.initialize_predicate(q_input))
        logits = self.predict(x, m, q)

        return {
            "m": m,
            "q": q,
            "logits": logits,
            "probabilities": logits.sigmoid(),
            "state_probs": None,
        }

    def forward(self, x, previous_m, previous_q, eta):
        batch = x.shape[0]
        if previous_m.shape != (batch, self.pair_dim):
            raise ValueError("共享记忆形状错误")
        if previous_q.shape != (
            batch, self.num_predicates, self.predicate_dim
        ):
            raise ValueError("类别记忆形状错误")
        if eta.shape != (batch, self.num_predicates, 2):
            raise ValueError("eta必须是[B,C,2]")

        # 所有状态和候选更新均读取同一份旧记忆。
        joined = self._join(x, previous_m, previous_q)
        conditioned = torch.cat([joined, eta], dim=-1)

        state_probs = self.state_predictor(conditioned).softmax(-1)
        candidate = torch.tanh(self.candidate_generator(joined))

        gate_logits = self.gate_generator(conditioned).reshape(
            batch, self.num_predicates, 4, self.predicate_dim
        )
        u_s, u_e, u_o, u_t = gate_logits.unbind(dim=2)

        g_s = u_s.sigmoid()
        g_e = g_s + (1 - g_s) * u_e.sigmoid()
        g_o = self.epsilon_occluded * u_o.sigmoid()
        d_t = (
            self.minimum_decay
            + (1 - self.minimum_decay) * u_t.sigmoid()
        )

        q_s = (1 - g_s) * previous_q + g_s * candidate
        q_e = (1 - g_e) * previous_q + g_e * candidate
        q_o = (1 - g_o) * previous_q + g_o * candidate
        q_t = (1 - d_t) * previous_q

        branches = torch.stack([q_s, q_e, q_o, q_t], dim=2)
        q = (state_probs.unsqueeze(-1) * branches).sum(dim=2)

        # 共享记忆独立更新，不被某一个predicate的终止状态清空。
        m = self.shared_gru(x, previous_m)
        logits = self.predict(x, m, q)

        return {
            "m": m,
            "q": q,
            "logits": logits,
            "probabilities": logits.sigmoid(),
            "state_probs": state_probs,
            "gates": {
                "stable": g_s,
                "evolving": g_e,
                "occluded": g_o,
                "termination_decay": d_t,
            },
            "branches": branches,
        }