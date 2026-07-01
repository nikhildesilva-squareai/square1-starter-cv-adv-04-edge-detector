"""Teacher model for object detection."""

import torch.nn as nn


def create_teacher_model(num_classes: int) -> nn.Module:
    """Create and return the teacher detection model.

    The teacher should be a CNN-based detector (e.g. a small ResNet or
    custom ConvNet) that serves as the accuracy ceiling for distillation.

    Args:
        num_classes: Number of object classes to detect.

    Returns:
        A PyTorch nn.Module ready for training.

    Raises:
        NotImplementedError: This is a stub for you to implement.
    """
    raise NotImplementedError(
        "Implement create_teacher_model — define a CNN-based detection model "
        "that will serve as the teacher for knowledge distillation."
    )
