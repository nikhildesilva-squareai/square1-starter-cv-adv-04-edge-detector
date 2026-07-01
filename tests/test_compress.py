"""Tests for the compression pipeline."""

import os
import tempfile

import pytest
import torch

from compress.teacher import create_teacher_model
from compress.export import export_to_onnx
from compress.benchmark import benchmark_latency


NUM_CLASSES = 3  # car, truck, motorcycle


class TestTeacherModel:
    """Tests for the teacher model."""

    def test_teacher_model_output_shape(self):
        """Teacher model should accept a 320x320 image batch and return
        class logits with the correct number of classes."""
        model = create_teacher_model(num_classes=NUM_CLASSES)
        model.eval()
        dummy_input = torch.randn(2, 3, 320, 320)
        output = model(dummy_input)
        assert output.shape[0] == 2, "Batch dimension should be preserved"
        assert output.shape[-1] == NUM_CLASSES or output.shape[1] == NUM_CLASSES, (
            f"Output should contain {NUM_CLASSES} class logits, got shape {output.shape}"
        )


class TestExport:
    """Tests for ONNX export."""

    def test_export_creates_onnx_file(self):
        """Exporting a model should create a valid .onnx file on disk."""
        model = create_teacher_model(num_classes=NUM_CLASSES)
        model.eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "test_model.onnx")
            result_path = export_to_onnx(model, input_shape=(1, 3, 320, 320), path=onnx_path)
            assert os.path.exists(result_path), f"ONNX file not found at {result_path}"
            assert os.path.getsize(result_path) > 0, "ONNX file should not be empty"


class TestBenchmark:
    """Tests for latency benchmarking."""

    def test_benchmark_returns_timing(self):
        """Benchmark should return a dict with mean_ms, std_ms, and fps."""
        # First create and export a model to benchmark
        model = create_teacher_model(num_classes=NUM_CLASSES)
        model.eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "bench_model.onnx")
            export_to_onnx(model, input_shape=(1, 3, 320, 320), path=onnx_path)

            result = benchmark_latency(onnx_path, input_shape=(1, 3, 320, 320), num_runs=5)
            assert isinstance(result, dict), "benchmark_latency should return a dict"
            for key in ("mean_ms", "std_ms", "fps"):
                assert key in result, f"Result missing key '{key}'"
                assert isinstance(result[key], (int, float)), f"'{key}' should be numeric"
                assert result[key] > 0, f"'{key}' should be positive"
