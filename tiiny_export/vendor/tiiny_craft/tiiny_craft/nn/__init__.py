"""Define parameter-owning modules once, then bind logical constants at the block boundary."""

from ..ops import KVCache, Normalization, RoPE, ScaledDotProductAttention
from ..ops.aggregate import Addcmul, Max, Mean, Min, Sum
from ..ops.attention_aux import MaskedAdd, SinksSoftmax
from ..ops.causal_mask import TriuMask
from ..ops.constant import Constant
from ..ops.creation import Arange
from ..ops.dynamic_image_resize import DynamicImageResize
from ..ops.dynamic_slice import DynamicSlice
from ..ops.einsum import Einsum
from ..ops.flash_attention import FlashAttention
from ..ops.gdr import GDRChunkScan, GDRRecurrentScan
from ..ops.gemm import Gemm
from ..ops.getitem import GetItem
from ..ops.grid_sample import GridSample
from ..ops.image_resize import ImageResize
from ..ops.indexing import BatchGather, GatherElements, GatherND
from ..ops.integer import BitShift, BitwiseAnd, BitwiseNot, FloorDiv
from ..ops.lut import LUT, LUTTable
from ..ops.mamba import Mamba2ChunkScan, Mamba2RecurrentScan
from ..ops.mamba1 import Mamba1SelectiveScan
from ..ops.masked_softmax import MaskedSoftmax, SinksMaskedSoftmax
from ..ops.matmul import GroupMatMul
from ..ops.metadata import DType, OnesLike, Shape, Size, Type_as, ZerosLike
from ..ops.moe import MoeBlock, MoeBlockOss
from ..ops.nonfinite import IsInf, IsNaN, NanToNum
from ..ops.normalization import AdaRMSNorm
from ..ops.one_hot import OneHot
from ..ops.padding import Pad
from ..ops.parametric import Celu, InverseSigmoid, Shrink, ThresholdedRelu
from ..ops.pooling import AdaptiveAvgPool2d, AdaptiveMaxPool2d, AvgPool2d, GlobalAveragePool, GlobalMaxPool, MaxPool2d
from ..ops.pooling1d import AvgPool1d, MaxPool1d
from ..ops.rearrange import (
    DepthToSpace,
    Flatten,
    Reshape,
    Roll,
    SpaceToDepth,
    Squeeze,
    Transpose,
    Unsqueeze,
)
from ..ops.resize import Resize
from ..ops.rnn import GRUScan, LSTMScan
from ..ops.scan import CumSum
from ..ops.scatter import IndexAdd, ScatterElements, ScatterND
from ..ops.shape import Chunk, Repeat, RepeatInterleave, Tile, Unbind
from ..ops.snake_beta import SnakeBeta
from ..ops.softmax import LogSoftmax
from ..ops.tri_inverse import GDRBlockTriInverse
from .activation import PReLU
from .bindings import ModelBindings
from .containers import ModuleList
from .convolution import (
    Conv1d,
    Conv2d,
    Conv3d,
    ConvTranspose1d,
    ConvTranspose2d,
    FusedConvReLU2d,
    is_depthwise_multiplier_1_conv1d,
)
from .embedding import Embedding
from .linear import Linear, SSFPLinear
from .model import Model
from .module import Module
from .moe import MoE
from .normalization import (
    BatchNorm,
    GroupNorm,
    InstanceNorm,
    InstanceNorm1d,
    InstanceNorm2d,
    LayerNorm,
    LayerNormChannelFirst,
    RMSNorm,
)
from .parameters import (
    NamedParameter,
    OperandLayout,
    Parameter,
    ParameterBundle,
    ParameterQuantization,
    ParameterSchema,
    WeightName,
)


__all__ = [
    "AdaRMSNorm",
    "AdaptiveAvgPool2d",
    "AdaptiveMaxPool2d",
    "Addcmul",
    "Arange",
    "AvgPool1d",
    "AvgPool2d",
    "BatchGather",
    "BatchNorm",
    "BitShift",
    "BitwiseAnd",
    "BitwiseNot",
    "Celu",
    "Chunk",
    "Constant",
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "CumSum",
    "DType",
    "DepthToSpace",
    "DynamicImageResize",
    "DynamicSlice",
    "Einsum",
    "Embedding",
    "FlashAttention",
    "Flatten",
    "FloorDiv",
    "FusedConvReLU2d",
    "GDRBlockTriInverse",
    "GDRChunkScan",
    "GDRRecurrentScan",
    "GRUScan",
    "GatherElements",
    "GatherND",
    "Gemm",
    "GetItem",
    "GlobalAveragePool",
    "GlobalMaxPool",
    "GridSample",
    "GroupMatMul",
    "GroupNorm",
    "ImageResize",
    "IndexAdd",
    "InstanceNorm",
    "InstanceNorm1d",
    "InstanceNorm2d",
    "InverseSigmoid",
    "IsInf",
    "IsNaN",
    "KVCache",
    "LSTMScan",
    "LUT",
    "LUTTable",
    "LayerNorm",
    "LayerNormChannelFirst",
    "Linear",
    "LogSoftmax",
    "Mamba1SelectiveScan",
    "Mamba2ChunkScan",
    "Mamba2RecurrentScan",
    "MaskedAdd",
    "MaskedSoftmax",
    "Max",
    "MaxPool1d",
    "MaxPool2d",
    "Mean",
    "Min",
    "Model",
    "MoE",
    "ModelBindings",
    "Module",
    "ModuleList",
    "MoeBlock",
    "MoeBlockOss",
    "NamedParameter",
    "NanToNum",
    "Normalization",
    "OneHot",
    "OnesLike",
    "PReLU",
    "Pad",
    "Parameter",
    "ParameterBundle",
    "ParameterQuantization",
    "ParameterSchema",
    "OperandLayout",
    "RMSNorm",
    "Repeat",
    "RepeatInterleave",
    "Reshape",
    "Resize",
    "RoPE",
    "Roll",
    "SSFPLinear",
    "ScaledDotProductAttention",
    "ScatterElements",
    "ScatterND",
    "Shape",
    "Shrink",
    "SinksMaskedSoftmax",
    "SinksSoftmax",
    "Size",
    "SnakeBeta",
    "SpaceToDepth",
    "Squeeze",
    "Sum",
    "ThresholdedRelu",
    "Tile",
    "Transpose",
    "TriuMask",
    "Type_as",
    "Unbind",
    "Unsqueeze",
    "WeightName",
    "ZerosLike",
    "is_depthwise_multiplier_1_conv1d",
]
