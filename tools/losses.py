import torch
import torch.nn.functional as F


def CrossEntropy2d(input, target, weight=None, size_average=True, ignore_index=-1):
    target = target.long()
    dim = input.dim()

    if dim == 2:
        valid = target != int(ignore_index)
        if not torch.any(valid):
            return input.sum() * 0.0

        return F.cross_entropy(
            input,
            target,
            weight=weight,
            reduction='mean',
            ignore_index=int(ignore_index),
        )

    elif dim == 4:
        output = input.view(input.size(0), input.size(1), -1)
        output = torch.transpose(output, 1, 2).contiguous()
        output = output.view(-1, output.size(2))

        target = target.view(-1)

        valid = target != int(ignore_index)
        if not torch.any(valid):
            return output.sum() * 0.0

        return F.cross_entropy(
            output,
            target,
            weight=weight,
            reduction='mean',
            ignore_index=int(ignore_index),
        )

    else:
        raise ValueError('Expected 2 or 4 dimensions (got {})'.format(dim))


def pixel_kl_loss(student_logits, teacher_logits, target=None, ignore_index=-1):
    teacher_prob = torch.softmax(teacher_logits.detach(), dim=1)
    student_log_prob = torch.log_softmax(student_logits, dim=1)

    loss = F.kl_div(
        student_log_prob,
        teacher_prob,
        reduction='none',
    ).sum(dim=1)  # [B, H, W]

    if target is None:
        return loss.mean()

    if target.ndim == 4:
        target = target.squeeze(1)

    if target.shape[-2:] != loss.shape[-2:]:
        target = F.interpolate(
            target.unsqueeze(1).float(),
            size=loss.shape[-2:],
            mode='nearest',
        ).squeeze(1).long()
    else:
        target = target.long()

    valid = target != int(ignore_index)
    valid &= target >= 0

    if not torch.any(valid):
        return loss.sum() * 0.0

    return loss[valid].mean()
