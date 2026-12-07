"""Fusion-priority projection of an auxiliary task's parameter gradients.

Inspired by PCGrad (Yu et al., "Gradient Surgery for Multi-Task Learning",
https://arxiv.org/abs/2001.06782). This is an asymmetric adaptation: the primary
image gradient is never projected. The first-order guarantee concerns the raw
combined gradient, not a subsequent AdamW/preconditioned optimizer update.
"""
import math

import torch


def _loss_gradients(loss, parameters, retain_graph=False):
    if loss is None or not loss.requires_grad or not parameters:
        return (None,) * len(parameters)
    return torch.autograd.grad(loss, parameters, retain_graph=retain_graph,
                               allow_unused=True, create_graph=False)


def _statistics(pairs):
    """Accumulate scalar products in double precision without a flat copy."""
    if not pairs:
        return 0., 0., 0.
    device = pairs[0][0].device
    pieces = []
    for primary, auxiliary in pairs:
        primary, auxiliary = primary.detach().double(), auxiliary.detach().double()
        pieces.append(torch.stack(((primary * auxiliary).sum(),
                                   primary.square().sum(), auxiliary.square().sum())).to(device))
    dot, primary_sq, auxiliary_sq = torch.stack(pieces).sum(0).cpu().tolist()
    if not all(math.isfinite(value) for value in (dot, primary_sq, auxiliary_sq)):
        raise FloatingPointError('Non-finite task gradients')
    return dot, primary_sq, auxiliary_sq


def _cosine(dot, primary_sq, auxiliary_sq):
    if primary_sq <= 0. or auxiliary_sq <= 0.:
        return 0.
    cosine = dot / math.sqrt(primary_sq) / math.sqrt(auxiliary_sq)
    return max(-1., min(1., cosine))


def fusion_priority_backward(image_loss, auxiliary_loss, parameters, max_aux_ratio=.5):
    """Assign combined gradients, protecting the image task on shared parameters.

    ``auxiliary_loss`` may be None or a constant. Shared parameters are precisely
    those with a non-None gradient from both losses (zero tensors still count).
    A conflicting *global* auxiliary gradient is projected off the primary one,
    then its shared norm is capped relative to the primary shared norm. Private
    task gradients retain their full values. Existing ``.grad`` values are
    replaced; no optimizer step or gradient accumulation is performed.

    Returns detached Python scalar diagnostics. No lower gradient bound is
    imposed, and a zero primary shared norm suppresses nonzero shared auxiliary
    gradients. The helper does not support higher-order differentiation.
    """
    max_aux_ratio = float(max_aux_ratio)
    if not math.isfinite(max_aux_ratio) or max_aux_ratio < 0.:
        raise ValueError('max_aux_ratio must be finite and nonnegative')
    for name, loss in (('image_loss', image_loss), ('auxiliary_loss', auxiliary_loss)):
        if loss is not None and (not isinstance(loss, torch.Tensor) or loss.numel() != 1):
            raise ValueError(f'{name} must be a scalar tensor or None')
    # Deduplicate common iterables without counting one parameter twice in the
    # global geometry. Frozen/unused parameters cannot retain stale gradients.
    provided = list({id(parameter): parameter for parameter in parameters}.values())
    trainable = [parameter for parameter in provided if parameter.requires_grad]
    primary = _loss_gradients(image_loss, trainable, retain_graph=True)
    auxiliary = _loss_gradients(auxiliary_loss, trainable)
    primary = [gradient.detach() if gradient is not None else None for gradient in primary]
    auxiliary = [gradient.detach() if gradient is not None else None for gradient in auxiliary]
    shared = [i for i, pair in enumerate(zip(primary, auxiliary))
              if pair[0] is not None and pair[1] is not None]
    before_dot, primary_sq, auxiliary_sq = _statistics(
        [(primary[i], auxiliary[i]) for i in shared])
    projected = before_dot < 0. and primary_sq > 0.
    if projected:
        coefficient = before_dot / primary_sq
        for i in shared:
            # Do not modify autograd's tensors in place. Work in double for the
            # projection so a large coefficient cannot overflow a float scalar.
            auxiliary[i] = (auxiliary[i].double() - coefficient * primary[i].double()).to(
                dtype=auxiliary[i].dtype)
    _, _, projected_sq = _statistics([(primary[i], auxiliary[i]) for i in shared])
    scale = 1.
    if projected_sq > 0.:
        limit = max_aux_ratio * math.sqrt(primary_sq)
        scale = min(1., limit / math.sqrt(projected_sq))
        if scale < 1.:
            for i in shared:
                auxiliary[i] = auxiliary[i] * scale
    after_dot, _, after_auxiliary_sq = _statistics(
        [(primary[i], auxiliary[i]) for i in shared])
    for parameter in provided:
        parameter.grad = None
    for parameter, image_gradient, auxiliary_gradient in zip(trainable, primary, auxiliary):
        if image_gradient is None:
            parameter.grad = auxiliary_gradient
        elif auxiliary_gradient is None:
            parameter.grad = image_gradient
        else:
            parameter.grad = image_gradient + auxiliary_gradient
    return dict(gradient_cos_before=_cosine(before_dot, primary_sq, auxiliary_sq),
                gradient_cos_after=_cosine(after_dot, primary_sq, after_auxiliary_sq),
                gradient_projected=float(projected), gradient_aux_scale=float(scale))
