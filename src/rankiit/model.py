"""Query-aware recurrent knowledge tracer with causal history attention."""
from __future__ import annotations
import math
import torch
from torch import nn


class QueryAwareKnowledgeTracer(nn.Module):
    """Predict next-item correctness from prior interaction history.

    Past events are encoded as (skill, correctness, difficulty). A GRU builds
    causal hidden states; the upcoming item's skill and difficulty then query
    those states through causal attention. The head returns one logit per
    timestep. At timestep t, only history through the current input event is
    visible, preventing future-interaction leakage.
    """
    def __init__(self, n_skills: int, skill_dim: int = 24, answer_dim: int = 8,
                 hidden_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.n_skills = n_skills
        self.hidden_dim = hidden_dim
        self.skill_embedding = nn.Embedding(n_skills, skill_dim)
        self.answer_embedding = nn.Embedding(2, answer_dim)
        self.history_difficulty = nn.Sequential(nn.Linear(1, 12), nn.GELU(), nn.Linear(12, 12))
        self.event_projection = nn.Sequential(
            nn.Linear(skill_dim + answer_dim + 12, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, num_layers=2, dropout=dropout)
        self.query_difficulty = nn.Sequential(nn.Linear(1, 12), nn.GELU(), nn.Linear(12, skill_dim))
        self.query_projection = nn.Linear(skill_dim, hidden_dim)
        self.key_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3 + skill_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, history_skill: torch.Tensor, history_correct: torch.Tensor,
                history_difficulty: torch.Tensor, query_skill: torch.Tensor,
                query_difficulty: torch.Tensor) -> torch.Tensor:
        # All inputs: [batch, time]. Output logits: [batch, time].
        hs = self.skill_embedding(history_skill.long())
        ha = self.answer_embedding(history_correct.long())
        hd = self.history_difficulty(history_difficulty.float().unsqueeze(-1))
        events = self.event_projection(torch.cat([hs, ha, hd], dim=-1))
        states, _ = self.gru(events)

        q_skill = self.skill_embedding(query_skill.long())
        q_diff = self.query_difficulty(query_difficulty.float().unsqueeze(-1))
        q = self.query_projection(q_skill + q_diff)
        keys = self.key_projection(states)
        values = self.value_projection(states)
        scores = torch.matmul(q, keys.transpose(1, 2)) / math.sqrt(self.hidden_dim)

        t = states.size(1)
        causal_mask = torch.triu(torch.ones(t, t, device=states.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, values)
        context = self.context_norm(context)

        features = torch.cat([states, context, q, q_skill], dim=-1)
        return self.head(features).squeeze(-1)

    @torch.no_grad()
    def predict_sequence(self, history_skill: torch.Tensor, history_correct: torch.Tensor,
                         history_difficulty: torch.Tensor, query_skill: torch.Tensor,
                         query_difficulty: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.sigmoid(self(history_skill, history_correct, history_difficulty,
                                  query_skill, query_difficulty))
