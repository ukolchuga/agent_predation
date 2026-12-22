"""LOLA-style shaping for the predator: it accounts for one modelled policy-gradient step of the victim."""
import torch
from torch.func import functional_call, jvp


def normalise(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / (x.std() + 1e-8)


def directional_scores(actor, obs: torch.Tensor, actions: torch.Tensor, tangent: tuple) -> torch.Tensor:
    """-> (T, B): d/de log pi(a | o; theta + e * tangent) at e = 0, one value per sample."""
    names = [name for name, _ in actor.named_parameters()]
    params = tuple(p.detach() for _, p in actor.named_parameters())

    def logp(*values):
        return functional_call(actor, dict(zip(names, values, strict=True)), (obs,)).log_prob(actions)

    return jvp(logp, params, tangent)[1]


def shaping_weights(x: torch.Tensor, adv_v: torch.Tensor, warmup: int) -> torch.Tensor:
    """x, adv_v (T, B) -> W (T - warmup, B), W_k = sum_t x_t * adv_v[max(t, k)]."""
    xa = x * adv_v
    later = xa.flip(0).cumsum(0).flip(0) - xa
    return (adv_v * x.cumsum(0) + later)[warmup:]


def lola_weights(victim, predator, batch_v: dict, batch_p: dict, warmup: int, close_steps: int) -> torch.Tensor:
    """-> (T - warmup, B) normalised extra advantage for the predator, 0 in the forced close.

    Victim step modelled as theta_v + alpha * grad_v J_v (J_v: its Lagrangian advantage). Predator wants
    grad_p [u . grad_v J_v], u = grad_v J_p; by the score-function rule this is a policy gradient of the
    predator with weight W_k = sum_t x_t * adv_v[max(t, k)], x_t = u . grad_v log pi_v(a_v,t)."""
    with torch.no_grad():
        adv_v = normalise(victim.targets(batch_v)[0])
        adv_p, critics = predator.targets(batch_p)
        start = critics["value_loss"][1][0]
        adv_p = normalise(torch.cat([(start - start.mean()).expand(warmup, -1), adv_p]))
    actor = victim.actor
    logp = actor(batch_v["obs"]).log_prob(batch_v["actions"])
    u = torch.autograd.grad((logp * adv_p).mean(), list(actor.parameters()))
    with torch.no_grad():
        x = directional_scores(actor, batch_v["obs"], batch_v["actions"], u)
        w = shaping_weights(x, adv_v, warmup)
        active = w[:w.shape[0] - close_steps]
        w[:w.shape[0] - close_steps] = normalise(active)
        w[w.shape[0] - close_steps:] = 0.0
    return w
