import math
from numbers import Real
from typing import Tuple, List
import torch
from torch.nn.functional import pad
import kornia
# from kornia.filters.kernels import normalize_kernel2d
import kornia.filters.filter as flt
from math import prod, sqrt, log
from scipy.special import exp1, erf
import numpy as np
import matplotlib.pyplot as plt

from .fft_conv import fft_conv
from .decorators import deprecated
from .torchbox import make_regular_grid, gridDef_plot_2d

def fft_filter(input: torch.Tensor, kernel: torch.Tensor,
             border_type: str = 'constant',
             normalized: bool = False) -> torch.Tensor:
    r"""Function that convolves a tensor with a kernel. This function is almost
    the function filter2d from kornia, adapted to work with 2d and 3d tensors.

    The function applies a given kernel to a tensor. The kernel is applied
    independently at each depth channel of the tensor. Before applying the
    kernel, the function applies padding according to the specified mode so
    that the output remains in the same shape.

    Parameters:
    ----------
    input (torch.Tensor):
        the input tensor with shape of :math:`(B, C, H, W)` or :math:`(B, C, D, H, W)`
    kernel (torch.Tensor):
        the kernel to be convolved with the input tensor.
        The kernel shape must be :math:`(1, kH, kW)` or :math:`(1, kD, kH, kW)`.
    border_type (str):
        the padding mode to be applied before convolving. The expected modes
        are: ``'constant'``, ``'reflect'``,``'replicate'``
        or ``'circular'``. Default: ``'reflect'``.
    normalized (bool):
        If True, kernel will be L1 normalized.

    Return:
    -------
        torch.Tensor: the convolved tensor of same size and numbers of channels
        as the input.
    """
    if not isinstance(input, torch.Tensor):
        raise TypeError("Input type is not a torch.Tensor. Got {}"
                        .format(type(input)))

    if not isinstance(kernel, torch.Tensor):
        raise TypeError("Input kernel type is not a torch.Tensor. Got {}"
                        .format(type(kernel)))

    if not isinstance(border_type, str):
        raise TypeError("Input border_type is not string. Got {}"
                        .format(type(kernel)))

    len_input_shape = len(input.shape)
    len_kernel_shape = len(kernel.shape)
    if not len_input_shape in [4,5] :
        raise ValueError("Invalid input shape, we expect BxCxHxW or BxCxDxHxW. Got: {}"
                         .format(input.shape))

    if not len_kernel_shape in [3,4]:
        raise ValueError("Invalid kernel shape, we expect 1xkHxkW or 1xkDxkHxkW. Got: {}"
                         .format(kernel.shape))

    if  len_input_shape != len_kernel_shape + 1:
        raise ValueError("Size of input and kernel do not match,"
                        +"we expect input.Size() == kernel.Size() + 1, "
                        +"got {} and {}".format(input.shape,kernel.shape) )

    borders_list: List[str] = ['constant', 'reflect', 'replicate', 'circular']
    if border_type not in borders_list:
        raise ValueError("Invalid border_type, we expect the following: {0}."
                         "Got: {1}".format(borders_list, border_type))

    # prepare kernel
    # b, c, h, w = input.shape
    c = input.shape[1]
    tmp_kernel: torch.Tensor = kernel.unsqueeze(0).to(input.device).to(input.dtype)
    if normalized and len_kernel_shape == 3:
        tmp_kernel = kornia.filters.kernels.normalize_kernel2d(tmp_kernel)[None]
    elif normalized and len_kernel_shape == 4:
        norm = tmp_kernel.abs().sum([2,3,4])
        tmp_kernel = tmp_kernel / norm[...,None,None]

    # pad the input tensor
    padding_shape: List[int] = flt._compute_padding(tmp_kernel.shape[2:])
    if border_type == "circular" and any(k // 2 > n for k, n in zip(kernel.shape[1:], input.shape[2:])):
        # torch circular padding can wrap only once. Large Gaussians on small images can wrap repeatedly.
        input_pad = input
        for axis, size in enumerate(reversed(input.shape[2:]), start=1):
            left, right = padding_shape[2 * (axis - 1):2 * axis]
            indices = torch.arange(-left, size + right, device=input.device) % size
            input_pad = input_pad.index_select(-axis, indices)
    else:
        input_pad = pad(input, padding_shape, mode=border_type)
    #b, c, hp, wp = input_pad.shape
    expand_list = len_input_shape * [-1]
    expand_list[0] = c
    return fft_conv(input_pad,tmp_kernel.expand(expand_list),
                    groups=c, padding=0, stride=1)


def get_gaussian_kernel1d(sigma,
                          dx = 1,
                          kernel_size = None,
                          normalized = True,
                          kernel_reach=3,
                          device='cpu',
                          dtype=torch.float):
    r"""Function that returns Gaussian filter coefficients.

    .. math::
        g(x) = \exp\left(\frac{-x^2}{2 \sigma^2}\right)

    Parameters:
    --------------

    kernel_size (int)
        the size of the kernel.
    dx (float)
        the spacing between the kernel points.
    normalized (bool)
        if True, the kernel will be L1 normalized. (divided by the sum of its elements)
    kernel_reach (int)
        value times sigma that controls the distance in pixels between
        the center and the edge of the kernel. The greater it is
        the closer we are to an actual gaussian kernel. (default = 6)
    sigma (float, Tensor)
         standard deviation of the kernel.
    device (torch.device)
        the desired device of the kernel.
    dtype (torch.dtype)
        the desired data type of the kernel.

    Returns:
    ________

    torch.Tensor: 1D tensor with the filter coefficients.

    Shape:
        - Output: :math:`(K,)`
    """
    if kernel_size is None:
        s = kernel_reach * 2
        kernel_size = max(s,int(sigma*s/dx)) + (1 - max(s,int(sigma*s/dx)) %2)
    if isinstance(sigma,int):
        sigma = float(sigma)
    if isinstance(sigma, float):
        sigma = torch.tensor([[sigma]], device=device, dtype=dtype)
    batch_size = sigma.shape[0]
    # TODO : Remove the dxs
    # x = torch.linspace(-kernel_size *dx / 2, kernel_size *dx/ 2, kernel_size,
    #                    device=device, dtype=dtype
    #                    ).expand(batch_size, -1)
    # linspace correction to ensure that the kernel is centered on zero exactly
    # x = x - x[0,torch.argmin(x.abs())]
    x = (torch.arange(kernel_size, device=sigma.device, dtype=sigma.dtype)
         - kernel_size // 2).expand(batch_size, -1)

    if kernel_size % 2 == 0:
        x = x + 0.5

    kernel = torch.exp(-x.pow(2.0) / (2 * sigma.pow(2.0)))
    if normalized:
        kernel = kernel / kernel.sum(dim=-1, keepdim=True)
    return kernel

def get_gaussian_kernel2d(
        sigma,
        dx =(1.,1.),
        kernel_size=None,
        normalized =True,
        kernel_reach=3,
    ):
    r"""Function that returns Gaussian filter coefficients.

    Parameters:
    -----------
    sigma (Tuple[float, float] or torch.Tensor):
        the standard deviation of the kernel.
    dx (Tuple[float, float]):
        length of pixels in each direction.
    kernel_size (Tuple[int, int] | None):
        the size of the kernel, if None, it will be automatically calculated.

    Returns:
        torch.Tensor: 2D tensor with the filter coefficients.

    Shape:
        - Output: :math:`(H, W)`
    """
    ksize_h, ksize_w = kernel_size if kernel_size is not None else (None,)*2
    sigma_h, sigma_w = [float(s) for s in sigma]
    dh, dw = [float(d) for d in dx]
    kernel_h: torch.Tensor = get_gaussian_kernel1d(sigma_h, dh, ksize_h, normalized, kernel_reach)
    kernel_w: torch.Tensor = get_gaussian_kernel1d(sigma_w, dw, ksize_w, normalized, kernel_reach)
    # print(f"kernel_h : {kernel_h.shape}, kernel_w : {kernel_w.shape}")
    # kernel_2d: torch.Tensor = torch.matmul(kernel_h[...,None], kernel_w)
    # print(kernel_h.shape)
    kernel_2d = kernel_h[:,:, None] * kernel_w[:,None, :]
    return kernel_2d

def get_gaussian_kernel3d(sigma,
                          dx=(1.,)*3 ,
                          kernel_size =None,
                          normalized =True,
                          kernel_reach=3,
                          ):
    r"""Function that returns Gaussian filter coefficients.

    Parameters:
    -----------
    sigma (Tuple[float, float, float] or torch.Tensor):
        the standard deviation of the kernel.
    dx (Tuple[float, float, float]):
        length of pixels in each direction.
    kernel_size (Tuple[int, int, int] | None):
        the size of the kernel, if None, it will be automatically calculated.
    kernel_reach (int):
        value times sigma that controls the distance in pixels between
        the center and the edge of the kernel. The greater it is
        the closer we are to an actual gaussian kernel. (default = 6)


    Returns:
    --------
    torch.Tensor: 3D tensor with the filter coefficients.

    """
    if kernel_size is None:
        kernel_size = (None,)*3
    if not isinstance(kernel_size, tuple) or len(kernel_size) != 3:
        raise TypeError(f"kernel_size must be a tuple of length three. Got {kernel_size}")
    if not ( isinstance(sigma, tuple) or isinstance(sigma,torch.Tensor)) or len(sigma) != 3:
        raise TypeError(f"sigma must be a tuple of length three. Got {sigma}")
    ksize_d, ksize_h, ksize_w= kernel_size
    sigma_d, sigma_h, sigma_w = [ float(s) for s in sigma]
    dd, dh, dw = [float(d) for d in dx]
    kernel_d: torch.Tensor = get_gaussian_kernel1d(sigma_d, dd, ksize_d, normalized, kernel_reach)
    kernel_h: torch.Tensor = get_gaussian_kernel1d(sigma_h, dh,ksize_h, normalized, kernel_reach)
    kernel_w: torch.Tensor = get_gaussian_kernel1d(sigma_w, dw, ksize_w, normalized, kernel_reach)
    # print(f"kernel_d : {kernel_d.shape},\n kernel_h : {kernel_h.shape},\n kernel_w : {kernel_w.shape}")

    kernel_3d = (kernel_d[:,:, None, None]
                 * kernel_h[:,None, :, None]
                 * kernel_w[:,None, None, :])

    return kernel_3d

def plot_gaussian_kernel_1d(
        kernel: torch.Tensor,
        sigma,
        ax =None,
        rotated = False
):
    r"""
    Function that plots a 1D Gaussian kernel.

    Parameters:
    -----------
    kernel (torch.Tensor):
        the kernel to be plotted.
    sigma (float):
        the standard deviation of the kernel.
    ax (matplotlib.axes.Axes | None):
        the axes to plot the kernel. If None, a new figure will be created.
    rotated (bool):
        if True, the kernel will be plotted horizontally.

    Returns:
    --------
    matplotlib.axes.Axes: the axes where the kernel was plotted.

    """
    kernel_size = kernel.shape[1]
    dist_from_center = float(kernel_size)/2
    x = torch.linspace(-dist_from_center,dist_from_center,kernel_size)

    try:
        kw = {'color':'gray','linestyle':'--'}
        line_1_x = [-sigma,-sigma]
        line_1_y = [0,kernel[0,x > -sigma][0]]
        line_1_kw = kw.copy()
        line_1_kw['label'] = f"K(sigma) ~= {kernel[0,x > -sigma][0]:.3f}"
        line_2_x = [sigma,sigma]
        line_2_y = [0,kernel[0,x < sigma][-1]]
        line_3_x = [x[0],x[-1]]
        line_3_y = [kernel[0,x > -sigma][0],kernel[0,x < sigma][-1]]
        plot_lines= True
    except TypeError:
        print("sigma is not a float, I suspect that the kernel is not purly gaussian.")
        plot_lines = False


    if ax is None:
        fig, ax = plt.subplots()
    ax.set_title(f'kernel sigma: {sigma}')
    if rotated:
        ax.plot(kernel[0].numpy(),x)
        if plot_lines:
            ax.plot(line_1_y,line_1_x,**line_1_kw)
            ax.plot(line_2_y,line_2_x,**kw)
            ax.plot(line_3_y,line_3_x,**kw)
        ax.set_xlabel('K')
        ax.set_ylabel('x')
    else:
        ax.plot(x,kernel[0].numpy())
        if plot_lines:
            ax.plot(line_1_x,line_1_y,**line_1_kw)
            ax.plot(line_2_x,line_2_y,**kw)
            ax.plot(line_3_x,line_3_y,**kw)
        ax.set_xlabel('x')
        ax.set_ylabel('K')
    ax.legend()
    return ax

def plot_gaussian_kernel_2d(kernel: torch.Tensor, sigma, axes=None):
    r"""
    Function that plots a 2D Gaussian kernel.

    Parameters:
    -----------
    kernel (torch.Tensor):
        the kernel to be plotted.
    sigma (Tuple[float, float]):
        the standard deviation of the kernel.
    axes (matplotlib.axes.Axes | None):
        the axes to plot the kernel. If None, a new figure will be created.

    Returns:
    --------
    matplotlib.axes.Axes: the axes where the kernel was plotted.
    """

    if axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(10, 5),constrained_layout=True)
    if len(axes.ravel()) == 4:
        axes[0,1].axis('off')
        axes = axes.ravel()[[True,False,True,True]]
    # plot kernel
    axes[1].imshow(kernel[0], cmap='cividis')
    axes[1].set_title(rf'Gaussian Kernel $\sigma$={sigma}')
    axes[1].axis('off')

    # plot kernel profile
    plot_gaussian_kernel_1d(kernel[:,:,kernel.shape[2]//2], sigma[0], ax=axes[2],rotated=True)
    plot_gaussian_kernel_1d(kernel[:,kernel.shape[1]//2], sigma[1], ax=axes[0])

    return axes

def plot_gaussian_kernel_3d(kernel: torch.Tensor, sigma ):
    r"""
    Function that plots a 3D Gaussian kernel.

    Parameters:
    -----------
    kernel (torch.Tensor):
        the kernel to be plotted.
    sigma (Tuple[float, float, float]):
        the standard deviation of the kernel.

    """

    fig = plt.figure(constrained_layout= True,figsize=(15,5))
    subfigs = fig.subfigures(1, 3)

    ax1 = subfigs[0].subplots(2,2)
    ax2 = subfigs[1].subplots(2,2)
    ax3 = subfigs[2].subplots(2,2)
    subfigs[0].suptitle(f"Axial")
    subfigs[1].suptitle(f"Sagittal")
    subfigs[2].suptitle(f"Coronal")

    plot_gaussian_kernel_2d(kernel[...,kernel.shape[3]//2], sigma[1:], axes=ax1)
    plot_gaussian_kernel_2d(kernel[:,:,kernel.shape[2]//2], sigma[::2], axes=ax2)
    plot_gaussian_kernel_2d(kernel[:,kernel.shape[1]//2], sigma[:2], axes=ax3)

def plot_kernel_on_image(kernelOperator,
                         subdiv = None,
                         image = None,
                         image_shape = None,
                         ax = None
                         ):


    kernel = kernelOperator.kernel
    print("kernel shape:",kernel.shape)
    if image is None:
        flag_image = False
    else:
        flag_image = True
        if image_shape is None:
            image_shape = image.shape

    id_grid = make_regular_grid(image_shape[2:], dx_convention='pixel')
    if ax is None:
        fig, ax = plt.subplots()
    if flag_image:
        ax.imshow(image[0,0].cpu(),cmap='gray')

    # Calculate the step size for the grid
    if subdiv is not None:
        if isinstance(subdiv, int):
            step = (image_shape[-2] // subdiv, image_shape[-1] // subdiv)
        else:
            step = tuple((s[0] // s[1] for s in zip(image_shape[-2:], subdiv)))

        gridDef_plot_2d(id_grid, step=step, ax=ax,alpha=.5,color = (.5,.5,.5))

    # Calculate the extent to center the kernel on the target image
    kernel_height, kernel_width = kernel[0].shape
    image_height, image_width = image_shape[2], image_shape[3]
    print('kernel shape:',kernel_height,kernel_width)
    extent = [
        (image_width - kernel_width)//2,
        (image_width - kernel_width)//2 + kernel_width,
        (image_height - kernel_height)//2,
        (image_height - kernel_height)//2 + kernel_height,
    ]
    # Display the kernel centered on the target image
    x = torch.linspace(
        (image_width - kernel_width)//2,
        (image_width - kernel_width)//2 + kernel_width,
        kernel_width
    )
    y = torch.linspace(
        (image_height - kernel_height)//2,
        (image_height - kernel_height)//2 + kernel_height,
        kernel_height
    )
    X, Y = torch.meshgrid(x, y)
    print('x, y', X.shape,Y.shape)
    contour = ax.contour(X.T, Y.T, kernel[0], alpha=1,
                         extent=extent,
                         cmap= "YlOrRd"
                         )
    # plot kernel edges
    ax.plot([extent[0],extent[1],extent[1],extent[0],extent[0]],
            [extent[2],extent[2],extent[3],extent[3],extent[2]],
            'r--')

    # Add labels to the contour lines
    ax.clabel(contour, inline=True, fontsize=8)
    try:
        sigma = tuple([s for s in kernelOperator.sigma])
    except AttributeError:
        sigma = kernelOperator.list_sigma
    ax.set_title(f"sigma = {sigma}, subdiv = {subdiv}")
    plt.show()
    return ax

def dx_convention_handler(dx_convention, dim):
    if isinstance(dx_convention, str):
        if dx_convention == 'pixel':
            return (1,)*dim
        else:
            raise ValueError(f"Kernel Operator classes can guess 'pixel' dx_convention"
                             f"only,  got {dx_convention}")
    elif isinstance(dx_convention, int) or isinstance(dx_convention, float):
        return (dx_convention,)*dim
    elif isinstance(dx_convention, tuple):
        if len(dx_convention) == dim:
            return dx_convention
        elif len(dx_convention) == 1:
            return dx_convention*dim
        else:
            raise ValueError(f"dx_convention must be a tuple of length {dim},"
                             f" got {len(dx_convention)}")


class DummyKernel:

    def __init__(self,*args):
        pass

    def __call__(self, x):
        return x  # Identité pour test simple

    def init_kernel(self, image):
        pass

    def get_all_arguments(self):
        return {
            "name": self.__class__.__name__
        }

class GaussianRKHS(torch.nn.Module):
    r""" Is equivalent to a gaussian blur. This function support 2d and 3d images in the
    PyTorch convention

    .. math::
        \mathrm{kernel} = \exp\left(\frac{-x^2}{2 \sigma^2}\right)

    if normalised is True, the kernel will be L1 normalised: `kernel = kernel / kernel.sum()`
    making it equivalent to factorizing by $\frac{1}{2 \pi}$ but less sensitive to the
    discretisation choices..

    Parameters:
    ---------------
    sigma (Tuple[float, float] or [float,float,float]):
        the standard deviation of the kernel.
    border_type (str):
        the padding mode to be applied before convolving.
        The expected modes are: ``'constant'``, ``'reflect'``,
        ``'replicate'`` or ``'circular'``. Default: ``'reflect'``.
    normalized (bool):
        If True, kernel will be L1 normalized. (kernle.max wil be 1)
    kernel_reach (int):
        value times sigma that controls the distance in pixels between
        the center and the edge of the kernel. The greater it is
        the closer we are to an actual gaussian kernel. (default = 6)

    Examples:
    ------------

    .. code-block:: python

         import torch
         import demeter.utils.torchbox as tb
         import demeter.utils.reproducing_kernels as rk

        img_name = '01'           # simple disk
        img_name = 'sri24'      # slice of a brain
        img = tb.reg_open(img_name,size = (300,300))
        sigma = (3,5)
        kernelOp = rk.GaussianRKHS(sigma)
        print(kernelOp)
        blured = kernelOp(img_data)
        fig,ax = plt.subplots(1,2)
        ax[0].imshow(img_data[0,0])
        ax[1].imshow(blured[0,0])
        plt.show()

    """

    def __init__(self,sigma : Tuple,
                 border_type: str = 'constant',
                 normalized: bool = True,
                 kernel_reach = 3,
                 **kwargs
                 ):
        # big_odd = lambda val : max(6,int(val*6)) + (1 - max(6,int(val*6)) %2)
        # kernel_size = tuple([big_odd(s) for s in sigma])
        self.sigma = sigma
        super().__init__()
        self._dim = len(sigma)
        self.kernel_reach = kernel_reach
        if self._dim == 2:
            self.kernel = get_gaussian_kernel2d(sigma, kernel_reach=kernel_reach,normalized=normalized)#[None]
            self.filter = flt.filter2d
        elif self._dim == 3:
            self.kernel = get_gaussian_kernel3d(sigma, kernel_reach=kernel_reach, normalized=normalized)#[None]
            # self.filter = flt.filter3d
            self.filter = fft_filter
        else:
            raise ValueError("Sigma is expected to be a tuple of size 2 or 3 same as the input dimension,"
                             +"len(sigma) == {}".format(len(sigma)))
        self.normalized = normalized
        self.border_type = border_type


        if max(self.kernel.shape) > 7:
            self.filter = fft_filter
        # print(f"filter used : {self.filter}")

    def get_all_arguments(self):
        """
        Return all the arguments used to initialize the class
        is used to save the class.

        :return: dict
        """

        args = {
            "name": self.__class__.__name__,
            "sigma": self.sigma,
            "border_type": self.border_type,
            "normalized": self.normalized,
            "kernel_reach": self.kernel_reach
        }
        return args

    def init_kernel(self,image):
        """
        Run at the integrator initialization. In this case, it checks if the
        sigma is a tuple of the right dimension according to the given image
        in the integrator.

        Args:
        -----
        image (torch.Tensor):
            the image to be convolved
        """

        if isinstance(self.sigma, tuple) and len(self.sigma) != len(image.shape[2:]) :
            raise ValueError(f"kernelOperator :{self.__class__.__name__}"
                             f"was initialised to be {len(self.sigma)}D"
                             f" with sigma = {self.sigma} and got image "
                             f"source.size() = {image.shape}"
                             )

    def __repr__(self) -> str:
        # the if is there for compatibilities with older versions
        sig_str= f'sigma :{self.sigma}' if hasattr(self,'sigma') else ''
        return self.__class__.__name__+\
        ','+str(self._dim)+'D '+\
        f'\n\tfilter :{self.filter.__name__}, '+sig_str+\
        f'\n\tkernel_size :{tuple(self.kernel.shape)}'+\
        f'\n\tkernel_reach :{self.kernel_reach}'+\
        f'\n\tnormalized :{self.normalized}'

    def forward(self, input: torch.Tensor):
        """
        Convolve the input tensor with the Gaussian kernel.

        Args:
        -----
        input (torch.Tensor):
            the input tensor with shape of :math:`(B, C, H, W)` or :math:`(B, C, D, H, W)`

        Returns:
        --------
        torch.Tensor: the convolved tensor of same size and numbers of channels as the input.
        """

        if (self._dim == 2 and len(input.shape) == 4) or (self._dim == 3 and len(input.shape) == 5):
            if (self.filter is flt.filter2d and self.border_type == "circular"
                    and any(k // 2 > n for k, n in zip(self.kernel.shape[1:], input.shape[2:]))):
                return fft_filter(input, self.kernel, self.border_type)
            return self.filter(input,self.kernel,self.border_type)
        else:
            raise ValueError(f"{self.__class__.__name__} was initialized "
                             f"with a {self._dim}D mask and input shape is : "
                             f"{input.shape}")

    def plot(self):
        if self._dim == 2:
            plot_gaussian_kernel_2d(self.kernel, self.sigma)
        elif self._dim == 3:
            plot_gaussian_kernel_3d(self.kernel, self.sigma)


class VolNormalizedGaussianRKHS(torch.nn.Module):
    r"""
    A kernel that preserves the value of the norm $V$ for different images resolution.

    Let $\sigma=(\sigma_h)_{1\leq h\leq d}$ be the standard deviation along the different coordinate in $\mathbb R^d$ and $B=B(0,1)$ the closed ball of radius $1$.  We denote $D=\text{diag}(\sigma_h^2)$ and we consider the kernel

    $$K(x,y)=\frac{1}{\mathrm{Vol}(D^{1/2} B)}\exp\left(-\frac{1}{2}\langle D^{-1}(x-y),(x-y)\rangle\right)D\,.$$

    call the \emph{anisotropic volume normalized gaussian kernel} (AVNG kernel).

    Parameters:
    -------------
    sigma (Tuple[float,float] or [float,float,float]):
        the standard deviation of the kernel.
    sigma_convention (str):
        default 'pixel'. expected modes are: {'pixel','continuous'}
        The unit `sigma` input should be considered as pixel or continuous.
    dx (Tuple[float,float] or [float,float,float]):
        the length of a pixel in each dimension.
        if the image is isotropic, dx_convention can be a float.
        If the image is anisotropic, dx_convention must be a tuple of length equal to the image dimension.
        The default value is 1. (equivalent to pixel unit)
    border_type (str):
        the padding mode to be applied before convolving.
        The expected modes are: ``'constant'``, ``'reflect'``,
        ``'replicate'`` or ``'circular'``. Default: ``'reflect'``.
    kernel_reach (int):
        the reach of the kernel assuming sigma = 1.
        For a given value of kernel reach, the kernel size is calculated as
        kernel_size = max(kernel_reach,int(sigma*kernel_reach/dx)) + (1 - max(kernel_reach,int(sigma*kernel_reach/dx)) %2)
        meaning that the kernel size is always odd and have (kernel_reach/2) * sigma pixel between the
        center and the kernel border. The default value is 6, should be
        enough for most of the applications, but if you notice negative V_norms,
        increasing this value might help.



    """
    def __init__(self,sigma: Tuple,
                 sigma_convention= 'pixel',
                 dx = (1,),
                 border_type: str = 'constant',
                 kernel_reach = 3,
                 **kwargs
                 ):

        # big_odd = lambda val : max(6,int(val*6)) + (1 - max(6,int(val*6)) %2)
        # kernel_size = tuple([big_odd(s) for s in sigma])
        self._dim = len(sigma)
        self.dx = dx_convention_handler(dx,self._dim)
        self.sigma_convention = sigma_convention
        self.kernel_reach = kernel_reach
        if sigma_convention == 'pixel':
            self.sigma = torch.tensor(sigma)
            self.sigma_continuous = torch.tensor(
                [s*d for d,s in zip(self.dx, sigma)]
            )
        elif sigma_convention == 'continuous':
            self.sigma_continuous = torch.tensor(sigma)
            self.sigma = torch.tensor(
                [s/d for d,s in zip(self.dx, sigma)]
            )
        else:
            raise ValueError("argument sigma_convention must be 'pixel' or 'continuous'"
                             f"got {sigma_convention}")
        super().__init__()

        # print("dx : ",self.dx)
        # print("sigma : ",self.sigma)
        # print("sigma_continuous : ",self.sigma_continuous)
        if self._dim == 2:
            self.kernel = get_gaussian_kernel2d(self.sigma ,kernel_reach=kernel_reach)#[None]
        elif self._dim == 3:
            self.kernel = get_gaussian_kernel3d(self.sigma, kernel_reach=kernel_reach)#[None]
        else:
            raise ValueError("Sigma is expected to be a tuple of size 2 or 3 same as the input dimension,"
                             +"len(sigma) == {}".format(len(sigma)))

        #  We normalize the kernel to multiply by the product of
        # dx / sigma_continuous, which is equal to 1/sigma.
        # ic(prod(self.sigma_continuous))

        self.kernel /=  prod(self.sigma_continuous)
        self.border_type = border_type


        # this filter works in 2d and 3d
        self.filter = fft_filter
        self.kwargs_filter = {
            'border_type':self.border_type,
            # 'behaviour': 'conv'
        }

        # kernel_size = self.kernel.shape[2:]
        # if max(kernel_size) > 7:
        #     self.filter = fft_filter
        # print(f"filter used : {self.filter}")

    def init_kernel(self,image):
        if isinstance(self.sigma, tuple) and len(self.sigma) != len(image.shape[2:]) :
            raise ValueError(f"kernelOperator :{self.__class__.__name__}"
                             f"was initialised to be {len(self.sigma)}D"
                             f" with sigma = {self.sigma} and got image "
                             f"source.size() = {image.shape}"
                             )
        self.sigma_continuous = self.sigma_continuous.to(image.device)
        self.sigma = self.sigma.to(image.device)

    def get_all_arguments(self):
        args = {
            "name": self.__class__.__name__,
            "sigma_convention": self.sigma_convention,
            "sigma": self.sigma if self.sigma_convention == 'pixel' else self.sigma_continuous,
            "border_type": self.border_type,
            "kernel_reach": self.kernel_reach,
            "dx": self.dx
        }
        return args

    def __repr__(self) -> str:
        # the if is there for compatibilities with older versions
        sig_str= f'\n\tsigma_pixel :{self.sigma}' if hasattr(self,'sigma') else ''
        sig_str+= f'\n\tsigma_continous :{self.sigma_continuous}' if hasattr(self, 'sigma_continuous') else ''
        return self.__class__.__name__+\
        ','+str(self._dim)+'D '+\
        f'\n\tfilter :{self.filter.__name__}, '+sig_str+\
        f'\n\tkernel_size :{tuple(self.kernel.shape)}'

    def forward(self, input: torch.Tensor):
        """
        Convolve the input tensor with the Gaussian kernel.

        Args:
        -------
        input (torch.Tensor):
            the input tensor with shape of :math:`(B, C, H, W)` or :math:`(B, C, D, H, W)`

        Returns:
        -----------
        torch.Tensor: the convolved tensor of same size and numbers of channels as the input.
        """

        if (self._dim == 2 and len(input.shape) == 4) or (self._dim == 3 and len(input.shape) == 5):
            view_sig = (1,-1) + (1,)*(len(input.shape)-2)
            # input *= self.sigma_continuous.to(input.device).view(view_sig)**2
            convol = self.filter(input,self.kernel,**self.kwargs_filter)
            convol *= self.sigma.view(view_sig).to(input.device)**2
            return convol
        else:
            raise ValueError(f"{self.__class__.__name__} was initialized "
                             f"with a {self._dim}D mask and input shape is : "
                             f"{input.shape}")

    def plot(self):
        if self._dim == 2:
            plot_gaussian_kernel_2d(self.kernel, self.sigma_continuous)
        elif self._dim == 3:
            plot_gaussian_kernel_3d(self.kernel, self.sigma_continuous)



class Multi_scale_GaussianRKHS(torch.nn.Module):
    r"""
    This class is a multiscale Gaussian RKHS. It is equivalent to a
    multiscale Gaussian blur. This function support 2d and 3d images in the
    PyTorch convention

    Let $\Gamma = { \sigma_1, \sigma_2, \ldots, \sigma_n}$ be a list of standard deviations.

    .. math:
         \mathrm{kernel}_\Gamma = \sum_{\sigma \in \Gamma} \frac {1}{nk_\sigma} \exp\left(\frac{-x^2}{2 \sigma^2}\right)

    where $n$ is the number of elements in $\Gamma$.
    if normalised is True, $k$ is equal to:
    $$k_\sigma = \sum_{x \in Omega}  \exp\left(\frac{-x^2}{2 \sigma^2}\right) $$
    else, $k$ is equal to 1.

    Parameters:
    --------------
    list_sigmas: List[Tuple[float,float] or Tuple[float,float,float]]
        the standard deviation of the kernel.

    Example:
    ------------

    .. code-block:: python

        import __init__
        import demeter.utils.reproducing_kernels as rk
        import demeter.utils.torchbox as tb
        import matplotlib.pyplot as plt
        import torch

        sigma= [(5,5),(7,7),(10,10)]
        kernelOp = rk.Multi_scale_GaussianRKHS(sigma)

        image = tb.RandomGaussianImage((100,100),5,'pixel').image()
        image_b = kernelOp(image)

        fig, ax = plt.subplots(2,2,figsize=(10,5))
        ax[0,0].imshow(kernelOp.kernel[0])
        ax[0,0].set_title('kernel 1')
        ax[0,1].plot(kernelOp.kernel[0][kernelOp.kernel[0].shape[0]//2])

        ax[1,0].imshow(image[0,0])
        ax[1,0].set_title('image')
        ax[1,1].imshow(image_b[0,0])
        ax[1,1].set_title('image_b')
        plt.show()

    """

    def __init__(self, list_sigmas,
                 normalized: bool = True,
                 **kwargs):
        if isinstance(list_sigmas,tuple):
            raise ValueError("List sigma must be a list of tuple, if you want to use "
                             "a single scale Gaussian RKHS please use the class "
                             "GaussianRKHS instead.")
        super(Multi_scale_GaussianRKHS, self).__init__()
        _ks = []
        self.product_sigma = 1
        self.normalized = normalized
        for sigma in list_sigmas:
            self.product_sigma *= prod(sigma)
            big_odd = lambda val : max(6,int(val*6)) + (1 - max(6,int(val*6)) %2)
            kernel_size = tuple([big_odd(s) for s in sigma])
            _ks.append(kernel_size)
        # Get the max of each dimension.
        self._dim = len(kernel_size)
        kernel_size = tuple([
            max([s[i] for s in _ks ]) for i in range(self._dim)
        ])
        self.list_sigma = list_sigmas

        if self._dim == 2:
            kernel_f = get_gaussian_kernel2d
            self.filter = fft_filter if max(kernel_size) > 7 else flt.filter2d
        elif self._dim == 3:
            kernel_f = get_gaussian_kernel3d
            self.filter = fft_filter
        else:
            raise ValueError("Sigma is expected to be a tuple of size 2 or 3 same as the input dimension,"
                             +"len(sigma[0]) == {}".format(len(list_sigmas[0])))


        self.kernel = torch.cat(
            [
                kernel_f(sigma,kernel_size=kernel_size, normalized=self.normalized)[None]
             for sigma in list_sigmas
            ]
        ).sum(dim=0)
        if normalized:
            self.kernel /= len(list_sigmas)
        #     self.kernel /= self.kernel.sum()


        self.border_type = 'constant'

    def init_kernel(self,image):
        for sig in self.list_sigma:
            if isinstance(sig, tuple) and len(sig) != len(image.shape[2:]) :
                raise ValueError(f"kernelOperator :{self.__class__.__name__}"
                                 f"was initialised to be {len(sig)}D"
                                 f" with list sigma = {self.list_sigma} and got image "
                                 f"source.size() = {image.shape}"
                                 )

    def get_all_arguments(self):
        args = {
            "name": self.__class__.__name__,
            "list_sigmas": self.list_sigma,
            "border_type": self.border_type,
            "normalized":self.normalized
        }
        return args

    def __repr__(self) -> str:
        # the if is there for compatibilities with older versions
        # TODO : Remove this line, it is dangerous:
        if not hasattr(self, "normalized"):
            self.normalized = False
        # END TODO:
        return self.__class__.__name__+\
                (f'(\n\tsigma :{self.list_sigma},'
                 f'\n\tkernel size :{tuple(self.kernel.shape)}'
                 f"\n\tnormalized : {self.normalized}\n)"
                 )
        # f'filter :{self.filter.__name__}, '+sig_str
        # ','+str(self._dim)+'D '+\

    def __call__(self, input : torch.Tensor):
        if (self._dim == 2 and len(input.shape) == 4) or (self._dim == 3 and len(input.shape) == 5):
            return self.filter(input,self.kernel,self.border_type) #* self.product_sigma
        else:
            raise ValueError(f"{self.__class__.__name__} was initialized "
                             f"with a {self._dim}D mask and input shape is : "
                             f"{input.shape}")

    def plot(self):
        if self._dim == 2:
            plot_gaussian_kernel_2d(self.kernel,self.list_sigma)
        elif self._dim == 3:
            plot_gaussian_kernel_3d(self.kernel,self.list_sigma)

class Multi_scale_GaussianRKHS_notAverage(torch.nn.Module):

    def __init__(self, list_sigmas):
        if isinstance(list_sigmas,tuple):
            raise ValueError("List sigma must be a list of tuple, if you want to use "
                             "a single scale Gaussian RKHS please use the class "
                             "GaussianRKHS instead.")
        super(Multi_scale_GaussianRKHS_notAverage, self).__init__()

        self.gauss_list = []
        for sigma in list_sigmas:
            self.gauss_list.append(VolNormalizedGaussianRKHS(sigma))



    def __repr__(self) -> str:
        # the if is there for compatibilities with older versions
        return self.__class__.__name__+\
                f'(sigma :{self.list_sigma})'
        # f'filter :{self.filter.__name__}, '+sig_str
        # ','+str(self._dim)+'D '+\

    def __call__(self, input : torch.Tensor):
        output = torch.zeros(input.shape,device=input.device)
        for gauss_rkhs in self.gauss_list:
            output += gauss_rkhs(input)/len(self.gauss_list)
        return output


class All_Scale_Anisotropic_Normalized_Gaussian_RKHS(torch.nn.Module):

    def __init__(self,
                 sigma,
                 k,
                 dx,
                 kernel_size = None,
                 sigma_convention = 'pixel'
                 ):
        super(All_Scale_Anisotropic_Normalized_Gaussian_RKHS, self).__init__()
        self.dx = dx
        if sigma_convention == 'pixel':
            self.sigma = torch.tensor(sigma)
            self.sigma_continuous = torch.tensor(
                [s*d for d,s in zip(self.dx, sigma)]
            )
        elif sigma_convention == 'continuous':
            self.sigma_continuous = torch.tensor(sigma)
            self.sigma = torch.tensor(
                [s/d for d,s in zip(self.dx, sigma)]
            )
        else:
            raise ValueError("argument sigma_convention must be 'pixel' or 'continuous'"
                             f"got {sigma_convention}")
        self._dim = len(sigma)
        self.k = k
        self.kernel_size = kernel_size
        if self._dim == 2:
            self.kernel = torch.Tensor(self._build_kernel_2d(self.sigma.numpy(), k, kernel_size))[None]
        elif self._dim == 3:
            self.kernel = torch.Tensor(self._build_kernel_3d(self.sigma.numpy(), k, kernel_size))[None]
        else:
            raise NotImplementedError("Only 2D and 3D are supported")

        self.filter = fft_filter
        self.kwargs_filter = {'border_type':'constant',
                              }

    def init_kernel(self,image):
        if isinstance(self.sigma, tuple) and len(self.sigma) != len(image.shape[2:]) :
            raise ValueError(f"kernelOperator :{self.__class__.__name__}"
                             f"was initialised to be {len(self.sigma)}D"
                             f" with sigma = {self.sigma} and got image "
                             f"source.size() = {image.shape}"
                             )
        self.sigma_continuous = self.sigma_continuous.to(image.device)
        self.sigma = self.sigma.to(image.device)

    def get_all_arguments(self):
        return {
            'name':self.__class__.__name__,
            'sigma':self.sigma,
            'k':self.k,
            'kernel_size':self.kernel_size
        }

    def __repr__(self):
        return (f"{self.__class__.__name__}+\
            (\n\tsigma={self.sigma},"
                f"\n\tsigma_continuous={self.sigma_continuous},"
                f"\n\t k={self.k},"
                f"\n\t dx={self.dx},"
                f"\n\t kernel_size={self.kernel.shape}\n)")

    def _build_x_(self, sigma, kernel_size = None) -> torch.Tensor:
        dx = 1  # pixel size
        if kernel_size is None:
            s = 5

            kernel_size = [
                max(s, int(sig * s / dx)) + (1 - max(s, int(sig * s / dx)) % 2)
                for sig in sigma
            ]
        arr_list = [
            np.arange(ks, dtype=np.float32) - (ks // 2)
            for ks in kernel_size
        ]
        mesh = tuple(
            list(
                np.meshgrid(*arr_list, indexing='ij')
             )#[::-1]  # reverse the order of the list
        )
        x = np.stack(mesh, axis = -1)

        x[x==0] = 1e-6
        return x

    def   _build_kernel_2d(self,sigma, k, kernel_size = None) -> torch.Tensor:
        def norm(x):
            # return np.abs(x).sum(axis = -1)**2
            return np.sum(x**2,axis = -1)

        if sigma is not np.ndarray:
            sigma = np.array(sigma)
        print(sigma.shape)
        if sigma.shape[0] != 2:
            raise ValueError("sigma must be a 2 elements vector")

        x = self._build_x_(sigma,  kernel_size)
        norm_x = norm(x / sigma[None,None]) / 2

        vol = np.prod(sigma)
        exp1_1 = exp1(norm_x)
        exp1_2 = exp1(norm_x * 2**(2 * (k + 1) ))
        print(np.isnan(exp1_1).sum(),np.isnan(exp1_2).sum())
        exp1_diff =  exp1(norm_x) - exp1(norm_x * 2**(2 * (k + 1) ))

        return exp1_diff / (2 * log(2) * vol)

    def _build_kernel_3d(self, sigma, k, kernel_size = None) -> torch.Tensor:
        def norm(x):
            # return np.abs(x).sum(axis = -1)**2
            return np.sqrt(np.sum(x**2,axis = -1))

        if sigma is not np.ndarray:
            sigma = np.array(sigma)
        print(sigma.shape)
        if sigma.shape[0] != 3:
            raise ValueError("sigma must be a 3 elements vector")

        x = self._build_x_(sigma,  kernel_size)
        norm_x = norm(x / sigma[None,None]) / sqrt(2)

        diff_erf = erf(norm_x * 2**(k + 1)) - erf(norm_x)
        vol = np.prod(sigma)

        return np.sqrt(2 *  np.pi) *  diff_erf / ( log(2) * vol * norm_x)

    def forward(self, input):
        """
        Convolve the input tensor with the  kernel.

        Args:
        -------
        input (torch.Tensor):
            the input tensor with shape of :math:`(B, C, H, W)` or :math:`(B, C, D, H, W)`

        Returns:
        -----------
        torch.Tensor: the convolved tensor of same size and numbers of channels as the input.
        """

        if (self._dim == 2 and len(input.shape) == 4) or (self._dim == 3 and len(input.shape) == 5):
            view_sig = (1,-1) + (1,)*(len(input.shape)-2)
            # input *= self.sigma_continuous.to(input.device).view(view_sig)**2
            convol = self.filter(input,self.kernel,**self.kwargs_filter)
            convol *= self.sigma.to(input.device).view(view_sig)**2
            return convol
        else:
            raise ValueError(f"{self.__class__.__name__} was initialized "
                             f"with a {self._dim}D mask and input shape is : "
                             f"{input.shape}")

def _get_sigma_monodim(X,nx,c=.1):
    """
    :param X: int : size of the image
    :param nx: int : number subdivisions of the grid
    :param c: float : value considered as negligible in the gaussian kernel
    :return: float : sigma
    """
    return sqrt(- (X/nx)**2 / 2 * log(c))

def get_sigma_from_img_ratio(img_shape,subdiv,c=.1):
    r"""The function get_sigma_from_img_ratio calculates the ideal
    $sigma$ values for a Gaussian kernel based on the desired grid
    granularity. Given an image $I$ of size $(H, W)$, the goal is to
    divide the image into a grid of $n_h$ (in the H direction) and
    $n_w$ (in the W direction). Suppose $x$ is at the center of a
    square in this $n_h \times n_w$ grid. We want to choose
    $\sigma = (\sigma_h, \sigma_w)$
    such that the Gaussian centered at $x$ is negligible outside
    the grid square.

    In other words, we want to find $\sigma$ such that:

    .. math::
        e^{\frac{ -\left(\frac{H}{n_h}\right)^2}{2 \sigma^2}} < c; \qquad c \in \mathbb{R}

     where $c$ is the negligibility constant.


    :param img_shape: torch.Tensor or Tuple[int] : shape of the image
    :param subdiv: int or Tuple[int] or List[Tuple[float]] or List[List[int]] :
        meant to encode the number of subdivisions of the grid, lets details
        the different cases:
         - int : the grid is divided in the same number of subdivisions in each direction
         - Tuple[int] : the grid is divided in the number of subdivisions given in the tuple
                            according to the dimensions of the image
         - List[Tuple[float]] : If a tuple is given, we consider that it contains values of sigmas
         - List[List[int]] : If a list of list is given, we consider that each element of the list
                            is a list of integers that represent the number of subdivisions in each direction
                            we simply apply the 'int case' to each element of the list.
    :param c: float : value considered as negligible in the gaussian kernel
    """


    def _check_subdiv_tuple_size(subdiv_, dim):
        if len(subdiv_) != dim:
            raise ValueError(f"input subdiv was given as a tuple {subdiv_},"
                             f" must be of length {dim} to match the"
                             f" image shape {img_shape}")
        for i in range(dim):
            # if not isinstance(subdiv_[i], int):
            #     raise ValueError(f"subdivisions must be integers")
            if subdiv_[i] > img_shape[i]:
                raise ValueError(f"subdivisions {subdiv_} must be smaller than the image shape {img_shape}")


    if isinstance(img_shape,torch.Tensor):
        img_shape = img_shape.shape
    if len(img_shape) in [4,5]: # 2D or 3D image
        img_shape = img_shape[2:]
    d = len(img_shape)
    if isinstance(subdiv,int):
        subdiv = [(subdiv,)*d]
    elif isinstance(subdiv,tuple):
        _check_subdiv_tuple_size(subdiv,d)
        subdiv = [subdiv]
    elif isinstance(subdiv,list):
        for sb in subdiv:
            if isinstance(sb,list):

                for j in range(len(sb)):
                    if not isinstance(sb[j],int):
                        raise ValueError(f"subdiv was given as a list of lists {subdiv},"
                                         f" all elements must be integers")
                    sb[j] = get_sigma_from_img_ratio(img_shape,sb[j],c)

            elif isinstance(sb,tuple):
                _check_subdiv_tuple_size(sb,d)
        return subdiv

    if len(subdiv) == 1:
        sigma = tuple([_get_sigma_monodim(u,s,c) for s,u in zip(subdiv[0],img_shape)])
        return sigma
    else:
        sigma = [
            tuple([_get_sigma_monodim(u,s,c) for s,u in zip(sb,img_shape)])
            for sb in subdiv
        ]

        return sigma


class _SelfAdjointLinear(torch.autograd.Function):
    """Memory-free reverse rule for a fixed self-adjoint linear operation."""

    @staticmethod
    def forward(ctx, field, application):
        ctx.application = application
        return application(field)

    @staticmethod
    def backward(ctx, grad_output):
        if torch.is_grad_enabled() and grad_output.requires_grad:
            grad_input = _SelfAdjointLinear.apply(grad_output, ctx.application)
        else:
            grad_input = ctx.application(grad_output)
        return grad_input, None


class PeriodicGaussianRKHS(torch.nn.Module):
    """Forward Gaussian convolution on a 2D torus, with unit-peak spatial weights."""

    def __init__(self, sigma):
        super().__init__()
        if isinstance(sigma, Real):
            sigma = (sigma, sigma)
        if isinstance(sigma, (str, bytes)):
            raise ValueError("sigma must be a pixel width or a (y, x) pair")
        self.sigma = tuple(float(s) for s in sigma)
        if len(self.sigma) != 2 or not all(math.isfinite(s) and s > 0 for s in self.sigma):
            raise ValueError("sigma must be one positive pixel width or a pair of finite positive widths (y, x)")
        self._symbol_cache = None

    def init_kernel(self, image):
        if image.ndim != 4:
            raise ValueError("PeriodicGaussianRKHS expects [B, C, H, W]")

    def get_all_arguments(self):
        return {"name": type(self).__name__, "sigma": self.sigma}

    def _apply(self, fn):
        self._symbol_cache = None
        return super()._apply(fn)

    def _convolve(self, field):
        height, width = field.shape[-2:]
        key = (height, width, field.dtype, field.device, self.sigma)
        cached = self._symbol_cache
        if cached is None or cached[0] != key:
            with torch.inference_mode(False), torch.no_grad():
                axes = []
                for size, sigma, fft in zip((height, width), self.sigma, (torch.fft.fft, torch.fft.rfft)):
                    # Periodize the sampled Gaussian, including all wraps on small images.
                    weights = get_gaussian_kernel1d(
                        sigma, normalized=False, kernel_reach=8, dtype=torch.float64
                    ).flatten()
                    offsets = torch.arange(weights.numel(), device=weights.device) - weights.numel() // 2
                    folded = weights.new_zeros(size).scatter_add_(0, offsets % size, weights)
                    axes.append(fft(folded).real.clamp_min_(0))  # Remove negative roundoff in the tail.
                symbol = (axes[0][:, None] * axes[1]).to(field)
                cached = (key, symbol)
                self._symbol_cache = cached
        return torch.fft.irfft2(torch.fft.rfft2(field) * cached[1], s=(height, width))

    def forward(self, field):
        if torch.is_grad_enabled() and field.requires_grad:
            return _SelfAdjointLinear.apply(field, self._convolve)
        return self._convolve(field)


class SobolevFluidOperator(torch.nn.Module):
    r"""Periodic finite-difference Sobolev operator on 2D pixel fields.

    .. math::
        L v = -\alpha \Delta v - \beta \nabla(\nabla \cdot v) + \gamma v,
        \qquad K = L^{-1}.

    For frequencies :math:`\theta_j=2\pi k_j/N_j`, define

    .. math::
        q_j=4\sin^2(\theta_j/2),\qquad s_j=\sin(\theta_j).

    With :math:`\lambda=\gamma+\alpha(q_x+q_y)`, the symbol is

    .. math::
        \widehat L=
        \begin{pmatrix}
        \lambda+\beta q_x & \beta s_xs_y \\
        \beta s_xs_y & \lambda+\beta q_y
        \end{pmatrix}.

    ``K`` is the exact frequency-wise inverse of this validated discrete
    operator.
    """

    def __init__(
        self,
        alpha=0.5,
        beta=0.5,
        gamma=0.001,
        *,
        boundary="periodic",
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.boundary = str(boundary)
        self._symbol_cache = None
        self._inverse_kernel_at_zero_cache = None

        if not all(math.isfinite(value) for value in (self.alpha, self.beta, self.gamma)):
            raise ValueError("alpha, beta, and gamma must be finite")
        if self.alpha < 0 or self.beta < 0 or self.gamma <= 0:
            raise ValueError("alpha and beta must be non-negative, and gamma must be positive")
        if self.boundary != "periodic":
            raise ValueError("SobolevFluidOperator requires boundary='periodic'")

    def _symbol(self, field):
        height, width = field.shape[-2:]
        key = (
            height, width, field.device, field.dtype,
            self.alpha, self.beta, self.gamma,
        )
        if self._symbol_cache is not None and self._symbol_cache[0] == key:
            return self._symbol_cache[1]

        theta_y = 2 * math.pi * torch.fft.fftfreq(
            height, device=field.device, dtype=field.dtype
        )[:, None]
        theta_x = 2 * math.pi * torch.fft.rfftfreq(
            width, device=field.device, dtype=field.dtype
        )[None, :]
        laplace_y = 4 * torch.sin(theta_y / 2).square()
        laplace_x = 4 * torch.sin(theta_x / 2).square()
        sin_y = torch.sin(theta_y)
        sin_x = torch.sin(theta_x)
        sin_y[0] = 0
        sin_x[:, 0] = 0
        if height % 2 == 0:
            sin_y[height // 2] = 0
        if width % 2 == 0:
            sin_x[:, -1] = 0

        diagonal = self.gamma + self.alpha * (laplace_x + laplace_y)
        l_xx = diagonal + self.beta * laplace_x
        l_xy = self.beta * sin_x * sin_y
        l_yy = diagonal + self.beta * laplace_y
        symbol = (l_xx, l_xy, l_yy)
        scale = torch.maximum(torch.maximum(l_xx.abs(), l_xy.abs()), l_yy.abs())
        scaled_xx = l_xx / scale
        scaled_xy = l_xy / scale
        scaled_yy = l_yy / scale
        scaled_determinant = scaled_xx * scaled_yy - scaled_xy.square()
        determinant = scale * scaled_determinant
        inverse_symbol = (
            scaled_yy / determinant,
            -scaled_xy / determinant,
            scaled_xx / determinant,
        )
        self._symbol_cache = key, symbol, inverse_symbol
        return symbol

    def _inverse_symbol(self, field):
        self._symbol(field)
        assert self._symbol_cache is not None
        return self._symbol_cache[2]

    def _apply(self, fn):
        self._symbol_cache = None
        self._inverse_kernel_at_zero_cache = None
        return super()._apply(fn)

    def inverse_kernel_at_zero(self, field):
        """Return the zero-offset 2x2 convolution block of ``K``."""
        inverse_symbol = self._inverse_symbol(field)
        assert self._symbol_cache is not None
        key = self._symbol_cache[0]
        if (
            self._inverse_kernel_at_zero_cache is not None
            and self._inverse_kernel_at_zero_cache[0] == key
        ):
            return self._inverse_kernel_at_zero_cache[1]

        width = field.shape[-1]
        weights = field.new_full((width // 2 + 1,), 2)
        weights[0] = 1
        if width % 2 == 0:
            weights[-1] = 1
        values = torch.matmul(torch.stack(inverse_symbol), weights).sum(dim=-1)
        values = values / (field.shape[-2] * width)
        block = torch.stack(
            (values[0], values[1], values[1], values[2])
        ).reshape(2, 2)
        self._inverse_kernel_at_zero_cache = key, block
        return block

    @staticmethod
    def _apply_symbol(field, symbol):
        field_hat = torch.fft.rfft2(field)
        field_x, field_y = field_hat.unbind(dim=1)
        xx, xy, yy = symbol
        result_hat = torch.empty_like(field_hat)
        torch.mul(xy, field_y, out=result_hat[:, 0])
        result_hat[:, 0].addcmul_(xx, field_x)
        torch.mul(xy, field_x, out=result_hat[:, 1])
        result_hat[:, 1].addcmul_(yy, field_y)

        # The component views otherwise keep the forward spectrum alive here.
        del field_hat, field_x, field_y
        return torch.fft.irfft2(result_hat, s=field.shape[-2:])

    def _apply_operator_impl(self, field):
        return self._apply_symbol(field, self._symbol(field))

    def apply_operator(self, field):
        """Apply the periodic finite-difference operator ``L``."""
        if torch.is_grad_enabled() and field.requires_grad:
            return _SelfAdjointLinear.apply(field, self._apply_operator_impl)
        return self._apply_operator_impl(field)

    def _apply_inverse_impl(self, field):
        return self._apply_symbol(field, self._inverse_symbol(field))

    def apply_inverse(self, field):
        """Apply the exact spectral inverse ``K = L^-1``.

        ``K`` is self-adjoint because its periodic frequency symbol is real and
        symmetric. Its exact reverse rule is therefore another application of
        ``K`` and does not need to retain the input or FFT intermediates.
        """
        if torch.is_grad_enabled() and field.requires_grad:
            return _SelfAdjointLinear.apply(field, self._apply_inverse_impl)
        return self._apply_inverse_impl(field)

    def forward(self, field):
        return self.apply_inverse(field)

    def extra_repr(self):
        return (
            f"alpha={self.alpha}, beta={self.beta}, gamma={self.gamma}, "
            f"boundary='{self.boundary}'"
        )

    def init_kernel(self, image):
        if image.ndim != 4:
            raise ValueError(f"SobolevFluidOperator supports only 2D images, got {image.shape}")

    def get_all_arguments(self):
        return {
            "name": self.__class__.__name__,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "boundary": self.boundary,
        }
