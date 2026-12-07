"""Independent per-modality pseudo supervision for two depth task heads.

No common arithmetic-mean target is constructed. Each trainable task receives
only its own frozen source prediction. These targets are relative estimates,
not ground truth or verified geometric accuracy.
"""
import math

import torch


TERMS = ('depth_rank', 'depth_interval', 'depth_value', 'depth_grad')
SUPERVISION_MODES = ('relation_interval', 'own_l1')


def own_teacher_target(batch, modality, valid):
    """Return the detached, sanitized target and mask of ONE modality."""
    if modality not in ('vis', 'ir'):
        raise ValueError('modality must be vis or ir')
    source = batch['depth_' + modality].detach()
    if source.ndim != 4 or source.shape[1] != 1 or valid.shape != source.shape:
        raise ValueError('Teacher depth/mask must be matching Bx1xHxW tensors')
    mask = valid.detach().bool() & torch.isfinite(source)
    target = torch.where(mask, torch.nan_to_num(source), 0.).clamp(0, 1)
    return target.detach(), mask.detach()


def masked_mean(value, mask):
    """Retain a graph-connected zero when there are no valid pixels."""
    mask = mask.bool()
    return torch.where(mask, value, 0.).sum() / mask.sum().clamp_min(1)


def _pair_slices(height, width):
    """Three spacings along horizontal, vertical and both diagonal directions."""
    for offset in (1, 2, 4):
        if width > offset:
            yield (..., slice(offset, None)), (..., slice(None, -offset))
        if height > offset:
            yield ((..., slice(offset, None), slice(None)),
                   (..., slice(None, -offset), slice(None)))
        if height > offset and width > offset:
            yield ((..., slice(offset, None), slice(offset, None)),
                   (..., slice(None, -offset), slice(None, -offset)))
            yield ((..., slice(offset, None), slice(None, -offset)),
                   (..., slice(None, -offset), slice(offset, None)))


def _own_task(predictions, target, valid, supervision, order_epsilon,
              order_margin, anchor_tolerance):
    if not isinstance(predictions, (tuple, list)) or not predictions:
        raise ValueError('Each modality requires a nonempty prediction sequence')
    for prediction in predictions:
        if prediction.shape != target.shape:
            raise ValueError('Each depth prediction must match its own teacher dimensions')
    zero = sum(prediction.sum()*0. for prediction in predictions)
    evidence = []
    count, supported = target.new_zeros(()), target.new_zeros(())
    for end, start in _pair_slices(*target.shape[-2:]):
        candidates = valid[end] & valid[start]
        delta = target[end]-target[start]
        accepted = candidates & (delta.abs() > order_epsilon)
        sign = torch.where(accepted, delta.sign(), 0.)
        evidence.append((end, start, candidates, accepted, sign, delta))
        count = count + candidates.sum()
        supported = supported + accepted.sum()
    denominator = count.clamp_min(1.)
    results = {name: zero for name in TERMS}
    rank_terms, interval_terms, value_terms, gradient_terms = [], [], [], []
    for prediction in predictions:
        numerator = prediction.sum()*0.
        if supervision == 'relation_interval':
            for end, start, _, accepted, sign, _ in evidence:
                difference = prediction[end]-prediction[start]
                violation = torch.relu(order_margin-sign*difference)
                numerator = numerator + torch.where(accepted, violation, 0.).sum()
            rank_terms.append(numerator/denominator)
            # Weakly anchor this head to its OWN teacher, without fitting an
            # exact value or any midpoint of the two different source maps.
            outside = (torch.relu(target-anchor_tolerance-prediction)
                       + torch.relu(prediction-target-anchor_tolerance))
            interval_terms.append(masked_mean(outside, valid))
        else:
            value_terms.append(masked_mean((prediction-target).abs(), valid))
            for end, start, candidates, _, _, delta in evidence:
                difference = prediction[end]-prediction[start]
                numerator = numerator + torch.where(candidates, (difference-delta).abs(), 0.).sum()
            gradient_terms.append(numerator/denominator)
    if supervision == 'relation_interval':
        results['depth_rank'] = sum(rank_terms)/len(predictions)
        results['depth_interval'] = sum(interval_terms)/len(predictions)
    else:
        results['depth_value'] = sum(value_terms)/len(predictions)
        results['depth_grad'] = sum(gradient_terms)/len(predictions)
    results['relation_support'] = (supported/denominator).detach()
    return results, supported.detach(), count.detach()


def dual_depth_task_loss(aux, batch, supervision='relation_interval',
                         order_epsilon=.03, order_margin=.02,
                         anchor_tolerance=.03):
    """Deep-supervise VIS/IR heads using independent fixed teacher evidence.

    Required aux entries are ``depth_predictions_vis``, ``depth_predictions_ir``
    (nonempty stage sequences), ``valid_vis`` and ``valid_ir``. Batch entries
    ``depth_vis`` and ``depth_ir`` are full-image-normalized source predictions.

    Default ranking uses every valid candidate pair in its denominator, even
    when the own teacher has no clear ordering. The weak tolerance band is
    own_teacher +/- anchor_tolerance. ``own_l1`` is an exact own-source value
    and signed-gradient baseline, never a shared mean target. Loss terms are
    equally averaged over stages within each head and then over the two heads.
    An entirely invalid head contributes zero, without rescaling the other head.

    Return differentiable losses and detached support diagnostics, both overall
    and with ``_vis``/``_ir`` suffixes. Overall support pools candidate counts;
    there is no cross-teacher conflict diagnostic because no common target is
    constructed or cross-teacher order agreement required.
    """
    if supervision not in SUPERVISION_MODES:
        raise ValueError(f'Unknown per-modality supervision: {supervision}')
    for name, setting in (('order_epsilon', order_epsilon),
                          ('order_margin', order_margin),
                          ('anchor_tolerance', anchor_tolerance)):
        if not math.isfinite(setting) or setting < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    result, per_modality, support_counts, candidate_counts = {}, {}, [], []
    for modality in ('vis', 'ir'):
        target, valid = own_teacher_target(batch, modality, aux['valid_' + modality])
        terms, supported, count = _own_task(aux['depth_predictions_' + modality],
            target, valid, supervision, order_epsilon, order_margin, anchor_tolerance)
        per_modality[modality] = terms
        result.update({name + '_' + modality: value for name, value in terms.items()})
        support_counts.append(supported)
        candidate_counts.append(count)
    for name in TERMS:
        result[name] = .5*(per_modality['vis'][name]+per_modality['ir'][name])
    result['relation_support'] = (sum(support_counts)/sum(candidate_counts).clamp_min(1.)).detach()
    return result
