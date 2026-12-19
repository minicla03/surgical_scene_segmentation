"""GPU diagnosis of the CRF extension: trivial inline kernel vs the CRF kernel."""
import os
import sys
from pathlib import Path

import torch
from functools import partial
print = partial(print, flush=True)
print("gpu:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "torch cuda", torch.version.cuda)
print("CUDA_MODULE_LOADING", os.environ.get("CUDA_MODULE_LOADING"))

from torch.utils.cpp_extension import load_inline
cuda_src = r'''
__global__ void addone(float* x, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]+=1.f;}
torch::Tensor run(torch::Tensor x){addone<<<(x.numel()+255)/256,256>>>(x.data_ptr<float>(), x.numel());
  auto e=cudaDeviceSynchronize(); TORCH_CHECK(e==cudaSuccess, cudaGetErrorString(e)); return x;}
'''
ext = load_inline("trivial_ext", cpp_sources="torch::Tensor run(torch::Tensor x);", cuda_sources=cuda_src,
                  functions=["run"], extra_cuda_cflags=["-gencode=arch=compute_89,code=sm_89",
                  "-gencode=arch=compute_86,code=sm_86"], build_directory=os.environ["EXTDIR"], verbose=False)
print("trivial kernel:", ext.run(torch.zeros(4, device="cuda")).tolist())

import Permutohedral_gpu
print("so:", Permutohedral_gpu.__file__)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.insid3.model_factory import import_official
import_official()
from utils.refinement import init_crf
crf, band, p = init_crf(1024, "cuda")
out = crf(torch.rand(1, 3, 64, 64, device="cuda"), torch.randn(1, 2, 64, 64, device="cuda"))
torch.cuda.synchronize()
print("CRF forward OK", tuple(out.shape))
