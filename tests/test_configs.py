"""The rebuilt configs must match the models logged in the notebook."""

from pathlib import Path

import pytest

DetectionModel = pytest.importorskip("ultralytics.nn.tasks").DetectionModel
CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.mark.parametrize(
    "name, parameters, strides",
    [
        ("yolov8n-bn-head", 4_246_883, [8, 16, 16]),
        ("yolov8-wide-p4p5", 10_428_783, [32, 16, 32]),
        ("yolov8n-bn-head-fixed", None, [8, 16, 32]),
    ],
)
def test_architecture(name, parameters, strides):
    model = DetectionModel(str(CONFIGS / f"{name}.yaml"), verbose=False)
    assert model.stride.tolist() == strides
    if parameters:
        assert sum(p.numel() for p in model.parameters()) == parameters
