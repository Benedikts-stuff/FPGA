
import torch
import torch.nn as nn
from torch.autograd import Function
from typing import Any, cast

class squared_hinge_loss(Function):
    @staticmethod
    def forward(ctx: Any, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(predictions, targets)
        output = 1.-predictions.mul(targets)
        output[output.le(0.)] = 0.
        loss = torch.mean(output.mul(output))
        return loss

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, None]:
       predictions, targets = ctx.saved_tensors
       output=1.-predictions.mul(targets)
       output[output.le(0.)]=0.
       grad_outputs.resize_as_(predictions).copy_(targets).mul_(-2.).mul_(output)
       grad_outputs.mul_(output.ne(0).float())
       grad_outputs.div_(predictions.numel())
       return grad_outputs, None

class SqrHingeLoss(nn.Module):
    # Squared Hinge Loss
    def __init__(self):
        super(SqrHingeLoss, self).__init__()

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, squared_hinge_loss.apply(input, target))
