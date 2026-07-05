from torch.nn import Module, Parameter
from torch.autograd import Function

import torch

try:
    import shift_cuda
except Exception:
    shift_cuda = None

class ShiftFunction(Function):
    
    @staticmethod
    def forward(ctx, input,xpos,ypos,stride=1):
        if stride==1:
            xpos = xpos
            ypos = ypos
        else:
            ypos = ypos + 0.5
            # ypos = ypos + 0.5
        output = shift_cuda.forward(input,xpos,ypos,stride)
        ctx.save_for_backward(input, output, xpos, ypos)
        ctx.stride = stride
        return output

    @staticmethod
    def backward(ctx, grad_output): 
        grad_output = grad_output.contiguous()
        input, output, xpos, ypos = ctx.saved_variables
        grad_input,grad_xpos,grad_ypos = shift_cuda.backward(grad_output, input, output, xpos, ypos, ctx.stride)
        return grad_input, grad_xpos, grad_ypos, None
        
class Shift(Module):

    def __init__(self, channel, stride, init_scale=3):
        super(Shift, self).__init__()

        self.stride = stride

        self.xpos = Parameter(torch.zeros(channel))
        self.ypos = Parameter(torch.zeros(channel))

        self.xpos.data.uniform_(-1e-8,1e-8)
        self.ypos.data.uniform_(-init_scale,init_scale)

    def forward(self, input):
        if shift_cuda is not None and input.is_cuda:
            return ShiftFunction.apply(input, self.xpos, self.ypos, self.stride)
        return self._torch_shift(input)

    def _torch_shift(self, input):
        """Portable bilinear implementation matching the CUDA kernel."""
        n, c, height, width = input.shape
        out_height = height // self.stride
        y = (
            torch.arange(out_height, device=input.device, dtype=input.dtype)
            * self.stride
        )
        if self.stride != 1:
            y = y + 0.5
        x = torch.arange(width, device=input.device, dtype=input.dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        grid_x = grid_x.unsqueeze(0) + self.xpos.to(input.dtype).reshape(c, 1, 1)
        grid_y = grid_y.unsqueeze(0) + self.ypos.to(input.dtype).reshape(c, 1, 1)

        x1 = torch.floor(grid_x)
        x2 = x1 + 1
        y1 = torch.floor(grid_y)
        y2 = y1 + 1

        flat_input = input.reshape(n, c, height * width)

        def gather(y_index, x_index):
            valid = (
                (y_index >= 0)
                & (y_index < height)
                & (x_index >= 0)
                & (x_index < width)
            )
            linear_index = (
                y_index.clamp(0, height - 1).long() * width
                + x_index.clamp(0, width - 1).long()
            )
            linear_index = (
                linear_index.reshape(1, c, -1)
                .expand(n, -1, -1)
                .contiguous()
            )
            values = torch.gather(flat_input, 2, linear_index)
            values = values.reshape(n, c, out_height, width)
            return values * valid.unsqueeze(0).to(input.dtype)

        q11 = gather(y1, x1)
        q21 = gather(y1, x2)
        q12 = gather(y2, x1)
        q22 = gather(y2, x2)
        dx = (grid_x - x1).unsqueeze(0)
        dy = (grid_y - y1).unsqueeze(0)
        return (
            q11 * (1 - dx) * (1 - dy)
            + q21 * dx * (1 - dy)
            + q12 * (1 - dx) * dy
            + q22 * dx * dy
        ).contiguous()
