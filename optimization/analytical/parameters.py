from dataclasses import dataclass

@dataclass
class TickParams:
    """Per-range parameters feeding the closed-form solution."""
    lower_idx: int 
    upper_idx: int
    lower: float
    upper: float
    lower_sqrt: float
    upper_sqrt: float
    q_hat: float
    q_hat_sqrt: float
    delta_inv_sqrt_full_range: float
    delta_inv_sqrt_part_range: float
    delta_sqrt_full_range: float
    delta_sqrt_part_range: float
    dx: float
    volumes_tokens0_in_range: float
    traversed_tokens0: float
    P: float
    R: float
    R_prime: float
    C: float
    A: float
    epsilon: float
    L_max: float
    L_min: float
    L_max_budget_dollars: float
    L_inner: float
    L_bar: float
    L_star: float
    L_B: float

