"""Small made-up recognizers and pictures: the tests need no face photographs and no downloads."""
import numpy as np
import pytest
import torch
from PIL import Image

SIZE = 32


@pytest.fixture
def net():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, stride=2), torch.nn.Tanh(), torch.nn.Flatten(), torch.nn.LazyLinear(32)).eval()


@pytest.fixture
def pictures():
    return torch.rand(20, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(1)) * 200 + 20


def write_onnx(path, seed=0, batch="n", size=SIZE, channel_weights=(1.0, 1.0, 1.0)):
    """A one-layer recognizer: weighted channels, flattened, a random projection, tanh."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(3 * size * size, 16)).astype(np.float32) / size
    c = np.asarray(channel_weights, dtype=np.float32).reshape(1, 3, 1, 1)
    nodes = [helper.make_node("Mul", ["x", "c"], ["a"]), helper.make_node("Flatten", ["a"], ["b"]),
             helper.make_node("MatMul", ["b", "w"], ["d"]), helper.make_node("Tanh", ["d"], ["z"])]
    graph = helper.make_graph(nodes, "toy", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [batch, 3, size, size])],
                              [helper.make_tensor_value_info("z", TensorProto.FLOAT, [batch, 16])],
                              [numpy_helper.from_array(c, "c"), numpy_helper.from_array(w, "w")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


@pytest.fixture
def album(tmp_path):
    """Three people with four pictures each, one folder per person."""
    rng = np.random.default_rng(0)
    for person in ("ana", "ben", "cid"):
        (tmp_path / "album" / person).mkdir(parents=True)
        for k in range(4):
            Image.fromarray(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)).save(tmp_path / "album" / person / f"{k}.png")
    return tmp_path / "album"
