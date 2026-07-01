"""Knowledge distillation from teacher to student model."""

import torch.nn as nn
from torch.utils.data import DataLoader


def distill(
    teacher: nn.Module,
    student: nn.Module,
    train_loader: DataLoader,
    epochs: int = 20,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> nn.Module:
    """Train the student model using knowledge distillation.

    Use soft labels from the teacher (scaled by temperature) combined with
    hard labels from the ground truth. The total loss should be:

        loss = alpha * KD_loss(soft_student, soft_teacher, T)
             + (1 - alpha) * CE_loss(student_logits, targets)

    Args:
        teacher: Pre-trained teacher model (frozen during distillation).
        student: Smaller student model to train.
        train_loader: DataLoader yielding (images, targets) batches.
        epochs: Number of training epochs.
        temperature: Softmax temperature for soft-label generation.
        alpha: Weight for the distillation loss vs. hard-label loss.

    Returns:
        The trained student model.

    Raises:
        NotImplementedError: This is a stub for you to implement.
    """
    raise NotImplementedError(
        "Implement distill — train the student using soft labels from the "
        "teacher with temperature scaling and a weighted loss."
    )
