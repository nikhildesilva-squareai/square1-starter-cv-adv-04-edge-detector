"""ONNX export and post-training quantisation."""

import torch.nn as nn


def export_to_onnx(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 3, 320, 320),
    path: str = "model.onnx",
) -> str:
    """Export a PyTorch model to ONNX format.

    Args:
        model: Trained PyTorch model.
        input_shape: NCHW input tensor shape.
        path: Output file path for the ONNX model.

    Returns:
        The path to the saved ONNX file.

    Raises:
        NotImplementedError: This is a stub for you to implement.
    """
    raise NotImplementedError(
        "Implement export_to_onnx — use torch.onnx.export to save the model "
        "with appropriate input/output names and dynamic axes."
    )


def quantize_onnx(model_path: str, output_path: str) -> str:
    """Apply INT8 post-training quantisation to an ONNX model.

    Use onnxruntime.quantization to reduce model size and improve
    inference speed on edge hardware.

    Args:
        model_path: Path to the input ONNX model.
        output_path: Path for the quantised ONNX output.

    Returns:
        The path to the quantised ONNX file.

    Raises:
        NotImplementedError: This is a stub for you to implement.
    """
    raise NotImplementedError(
        "Implement quantize_onnx — use onnxruntime.quantization to apply "
        "INT8 post-training quantisation."
    )
