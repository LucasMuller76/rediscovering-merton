import merton


def test_package_imports():
    assert isinstance(merton.__version__, str)


def test_torch_available():
    import torch

    x = torch.ones(3)
    assert float(x.sum()) == 3.0
