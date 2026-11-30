# Troubleshooting

- **Out of memory at inference.** The clip runs in a single pass. Use a larger GPU, or shorten the clip with `--num-frames`. Chunking would change the result.

## First `visualize.py` run is slow

gsplat compiles its CUDA kernels on first use (a few minutes, cached afterwards). This needs a CUDA toolkit (`nvcc`) on the `PATH`, e.g. `export PATH=/usr/local/cuda-12.4/bin:$PATH`.

## `GLIBC_2.32' not found` when importing pytorch3d

The prebuilt pytorch3d wheel needs glibc 2.32 or newer (Ubuntu 22.04+, RHEL 9+). On older systems (e.g. RHEL 8) build it from source instead. This needs a CUDA toolkit on the `PATH` and GCC 9 or newer (RHEL 8 ships GCC 8, so take it from conda):

```bash
conda install -y -c conda-forge gxx_linux-64=11 && conda deactivate && conda activate <env>   # sets CC/CXX
pip uninstall -y pytorch3d
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
```
