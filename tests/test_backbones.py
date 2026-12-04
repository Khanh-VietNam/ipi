"""Unit tests for the Sprint 2 DSCNN backbone."""

import pytest
import torch
from torch import nn

from models.backbones import DSCNN, DepthwiseSeparableBlock


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


@pytest.mark.parametrize(
    "shape",
    [(2, 49, 10), (2, 1, 49, 10), (1, 49, 10)],
)
def test_forward_shape(shape):
    model = DSCNN(num_classes=12).eval()

    with torch.no_grad():
        logits = model(torch.randn(*shape))

    assert logits.shape == (shape[0], 12)
    assert torch.isfinite(logits).all()


def test_equivalent_input_formats():
    model = DSCNN(num_classes=12).eval()
    x = torch.randn(2, 49, 10)

    with torch.no_grad():
        torch.testing.assert_close(
            model(x), model(x.unsqueeze(1))
        )


@pytest.mark.parametrize(
    "classes, channels, blocks",
    [(3, 8, 1), (12, 32, 2), (35, 64, 4)],
)
def test_configurable_backbone(
    classes, channels, blocks
):
    model = DSCNN(classes, channels, blocks).eval()
    x = torch.randn(2, 49, 10)

    with torch.no_grad():
        features = model.forward_features(x)
        logits = model(x)

    assert len(model.blocks) == blocks
    assert features.shape == (2, channels, 25, 5)
    assert logits.shape == (2, classes)


def test_depthwise_separable_block():
    block = DepthwiseSeparableBlock(8, 16)

    assert block.depthwise[0].groups == 8
    assert block.depthwise[0].out_channels == 8
    assert block.pointwise[0].kernel_size == (1, 1)
    assert block.pointwise[0].groups == 1

    x = torch.randn(2, 8, 25, 5)

    assert block(x).shape == (2, 16, 25, 5)


def test_backward_and_optimizer_step():
    model = DSCNN(
        num_classes=12,
        channels=8,
        num_blocks=2,
    )

    model.train()

    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.01
    )

    x = torch.randn(4, 49, 10)
    labels = torch.tensor([0, 1, 2, 3])

    before = model.classifier.weight.detach().clone()

    optimizer.zero_grad()

    loss = nn.CrossEntropyLoss()(model(x), labels)

    assert torch.isfinite(loss)

    loss.backward()

    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()

    optimizer.step()

    assert not torch.equal(
        before, model.classifier.weight.detach()
    )


def test_default_parameter_count():
    model = DSCNN(num_classes=12)

    count = sum(
        p.numel() for p in model.parameters()
    )

    assert count == 21196


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_classes": 0},
        {"num_classes": 12, "channels": 0},
        {"num_classes": 12, "num_blocks": -1},
        {"num_classes": True},
        {"num_classes": 12, "channels": 2.5},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        DSCNN(**kwargs)


@pytest.mark.parametrize(
    "shape",
    [
        (49, 10),
        (2, 10, 49),
        (2, 3, 49, 10),
        (2, 49, 11),
    ],
)
def test_invalid_input_shape(shape):
    model = DSCNN(num_classes=12)

    with pytest.raises(
        ValueError, match="Expected input shape"
    ):
        model(torch.randn(*shape))
