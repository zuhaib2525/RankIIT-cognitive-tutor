"""Synthetic learner simulator used to exercise the end-to-end pipeline.

This is deliberately synthetic data. It is not a JEE dataset and is not evidence
of real-world student performance. Each simulated learner has concept-specific
latent mastery, ability and learning rates; question difficulty and practice
history influence correctness.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple
import numpy as np

SKILL_NAMES = [
    "Functions", "Limits & Continuity", "Differentiation", "Integration",
    "Quadratic Equations", "Complex Numbers", "Electrostatics", "Kinematics",
    "Current Electricity", "Rotational Dynamics",
]


class InteractionSplit(NamedTuple):
    train: tuple[np.ndarray, np.ndarray, np.ndarray]
    validation: tuple[np.ndarray, np.ndarray, np.ndarray]
    test: tuple[np.ndarray, np.ndarray, np.ndarray]


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_synthetic_learners(
    n_students: int = 3600,
    seq_len: int = 48,
    n_skills: int = len(SKILL_NAMES),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate skill IDs, difficulty and outcomes with student-level dynamics.

    Returns arrays of shape [students, time]: skills (int), difficulty (float),
    and correctness (float). The generator is deterministic for a fixed seed.
    """
    if n_students < 10 or seq_len < 5:
        raise ValueError("Use at least 10 students and 5 interactions per student.")
    rng = np.random.default_rng(seed)
    skills = np.zeros((n_students, seq_len), dtype=np.int64)
    difficulty = np.zeros((n_students, seq_len), dtype=np.float32)
    correct = np.zeros((n_students, seq_len), dtype=np.float32)

    skill_challenge = np.linspace(-0.12, 0.18, n_skills) + rng.normal(0, 0.025, n_skills)
    skill_challenge = skill_challenge.astype(np.float64)

    for student in range(n_students):
        overall_ability = rng.normal(0.0, 0.34)
        mastery = rng.beta(2.0, 2.6, size=n_skills) * 0.82 + 0.06
        learning_rate = rng.uniform(0.010, 0.040, size=n_skills)
        retention = rng.uniform(0.985, 0.999, size=n_skills)
        practice_count = np.zeros(n_skills, dtype=np.int32)

        for t in range(seq_len):
            # A mix of balanced practice and weakness-targeted practice.
            weakness = np.exp(-2.2 * mastery)
            weakness = weakness / weakness.sum()
            if rng.random() < 0.58:
                skill = int(rng.choice(n_skills, p=weakness))
            else:
                skill = int(rng.integers(0, n_skills))

            q_diff = float(rng.beta(2.0, 2.0))
            # Correctness depends on current concept mastery, student ability,
            # concept challenge and item-level difficulty.
            latent = 4.25 * (
                mastery[skill] + 0.30 * overall_ability
                - 0.48 - skill_challenge[skill] - 0.30 * (q_diff - 0.5)
            )
            p_correct = float(_sigmoid(latent))
            outcome = float(rng.random() < p_correct)

            skills[student, t] = skill
            difficulty[student, t] = q_diff
            correct[student, t] = outcome

            # Practice updates the selected concept; incorrect answers still
            # provide some learning signal but less than successful retrieval.
            practice_count[skill] += 1
            gain = learning_rate[skill] * (0.30 + 0.70 * outcome) * (0.75 + 0.5 * q_diff)
            mastery[skill] = np.clip(mastery[skill] + gain, 0.025, 0.985)
            # A small amount of forgetting on concepts not practised this turn.
            unpractised = np.arange(n_skills) != skill
            mastery[unpractised] *= retention[unpractised]

    return skills, difficulty, correct


def split_by_student(
    skills: np.ndarray,
    difficulty: np.ndarray,
    correct: np.ndarray,
    seed: int = 42,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> InteractionSplit:
    """Split whole learners so no student's sequence crosses partitions."""
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1):
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train + validation fractions must be less than one.")
    n = len(skills)
    order = np.random.default_rng(seed).permutation(n)
    n_train = int(n * train_fraction)
    n_val = int(n * validation_fraction)
    ids = (order[:n_train], order[n_train:n_train+n_val], order[n_train+n_val:])
    pack = lambda idx: (skills[idx], difficulty[idx], correct[idx])
    return InteractionSplit(pack(ids[0]), pack(ids[1]), pack(ids[2]))
