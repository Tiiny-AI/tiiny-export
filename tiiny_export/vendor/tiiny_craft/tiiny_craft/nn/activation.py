"""Checkpoint-backed channelwise activation parameters."""


from ..ops.parametric import prelu
from ..ops.tensor_core import f16_shape, reshape
from ..types import Tensor
from .module import Module
from .parameters import Parameter


class PReLU(Module):
    """Declare checkpoint slopes; no eager weight initialization or loading."""

    def __init__(self, num_parameters: int = 1) -> None:
        if type(num_parameters) is not int or num_parameters <= 0:
            raise ValueError("num_parameters must be a positive integer")
        self.num_parameters = num_parameters
        self.weight = Parameter((num_parameters,))

    def forward(self, x: Tensor) -> Tensor:
        shape = f16_shape(x)
        if self.num_parameters == 1:
            return prelu(x, self.weight.value())
        if len(shape) < 2 or shape[1] != self.num_parameters:
            raise ValueError("channelwise PReLU requires input axis 1 to match num_parameters")
        weight = reshape(self.weight.value(), (1, self.num_parameters, *((1,) * (len(shape) - 2))))
        return prelu(x, weight)

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)
