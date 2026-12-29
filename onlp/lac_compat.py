"""
Runs Baidu LAC 2.1.2 (Apache-2.0, code and model) on PaddlePaddle 2.6, which no longer has the old
paddle.fluid inference API that LAC imports. Only what LAC's inference path uses is provided:
AnalysisConfig, create_paddle_predictor, PaddleTensor, CPUPlace and Executor. Import this module before LAC.
"""

import sys
import types

import numpy as np
import paddle
import paddle.inference as pi


class PaddleTensor:
    def __init__(self, data):
        self.data_np = np.asarray(data)
        self.lod = []
        self.shape = list(self.data_np.shape)


def AnalysisConfig(model_dir):
    cfg = pi.Config(model_dir)
    cfg.disable_gpu()
    return cfg


class _Data:
    def __init__(self, arr):
        self._arr = arr

    def int64_data(self):
        return self._arr.reshape(-1).astype("int64").tolist()


class _Out:
    def __init__(self, arr, lod):
        self.lod = lod
        self.data = _Data(arr)


class _Predictor:
    def __init__(self, cfg):
        self.p = pi.create_predictor(cfg)

    def run(self, tensors):
        for name, t in zip(self.p.get_input_names(), tensors):
            h = self.p.get_input_handle(name)
            x = t.data_np.reshape(t.shape) if t.shape else t.data_np
            h.reshape(list(x.shape))
            h.copy_from_cpu(x)
            if t.lod:
                h.set_lod([list(map(int, level)) for level in t.lod])
        self.p.run()
        out = []
        for name in self.p.get_output_names():
            h = self.p.get_output_handle(name)
            out.append(_Out(h.copy_to_cpu(), h.lod()))
        return out


def create_paddle_predictor(cfg):
    return _Predictor(cfg)


core = types.ModuleType("paddle.fluid.core")
core.PaddleTensor = PaddleTensor
core.AnalysisConfig = AnalysisConfig
core.create_paddle_predictor = create_paddle_predictor

fluid = types.ModuleType("paddle.fluid")
fluid.core = core
fluid.CPUPlace = paddle.CPUPlace
fluid.Executor = paddle.static.Executor
fluid.is_compiled_with_cuda = paddle.is_compiled_with_cuda


def _missing(name):
    raise AttributeError(f"paddle.fluid.{name} is not provided by ows.lac_compat (training is not supported)")


fluid.__getattr__ = _missing
sys.modules["paddle.fluid"] = fluid
sys.modules["paddle.fluid.core"] = core
paddle.fluid = fluid
paddle.enable_static()
