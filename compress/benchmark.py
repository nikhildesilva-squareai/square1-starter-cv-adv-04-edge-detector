"""Latency benchmarking for model variants."""


def benchmark_latency(
    model_path: str,
    input_shape: tuple[int, ...] = (1, 3, 320, 320),
    num_runs: int = 100,
    num_warmup: int = 10,
) -> dict:
    """Benchmark inference latency of an ONNX model.

    Run the model for num_warmup + num_runs iterations and report
    timing statistics.

    Args:
        model_path: Path to the ONNX model file.
        input_shape: NCHW input tensor shape.
        num_runs: Number of timed inference runs.
        num_warmup: Number of warm-up runs (excluded from timing).

    Returns:
        Dict with keys: "mean_ms", "std_ms", "fps", "num_runs".

    Raises:
        NotImplementedError: This is a stub for you to implement.
    """
    raise NotImplementedError(
        "Implement benchmark_latency — load the ONNX model with "
        "onnxruntime.InferenceSession, run warm-up + timed iterations, "
        "and return timing statistics."
    )
