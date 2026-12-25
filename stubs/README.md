# Native API Type Declarations

These project-local `.pyi` files describe the subset of native GPU APIs used by
trtvideo's production frame path and engine builder. They are not replacement
Python modules or complete vendor SDK typings. Both mypy and ty resolve them
first in the lightweight and full-dependency checks images. The installed
`cuda-bindings==13.5.0` wheel contains Cython extensions and `.pxd` files, but
no `.pyi` or `py.typed`. Without the local declarations the checkers lose the
distinction between a device pointer, a stream and an event. CV-CUDA 0.19
does ship typings; our subset describes the structural buffers used by
trtvideo rather than requiring the vendor's nominal `ExternalBuffer` type;
the wheel also annotates `Tensor.cuda()` as `object`, which loses the fields
we check on the exported CUDA Array Interface.
They are not installed in the production wheel or added to runtime `PYTHONPATH`.

## Sources

The baseline declarations were checked against the packages in
`trtvideo:typecheck-runtime`:

| Package | Version | Signature source |
|---|---|---|
| TensorRT | 11.5.0.61 | Installed Python API docstrings and [runtime API](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/Runtime.html) |
| cuda-bindings | 13.5.0 | Installed runtime, driver and NVRTC signatures/docstrings; [runtime bindings](https://nvidia.github.io/cuda-python/cuda-bindings/latest/module/runtime.html) |
| cvcuda-cu13 | 0.19.0 | Installed pybind signatures and [tensor API](https://cvcuda.github.io/CV-CUDA/_python_api/nvcv/tensor.html) |
| PyNvVideoCodec | 2.2.4 | Installed `ThreadedDecoder.py`, demuxer, decoder, encoder and exception pybind types |

TensorRT 11.5.0.61 is the Docker baseline, not the native install pin. A
spot check against the locked 11.5.0.63 Linux wheel found matching Python
signatures for deserialization, shape/dtype/stride queries, address binding,
enqueue and optimization-profile setup. This does not establish engine
portability between the two runtimes.

CV-CUDA and codec extensions cannot be imported without NVIDIA driver libraries.
Their embedded pybind signatures can also be inspected in the installed `.so`
files; this does not verify GPU execution. Prefer live API inspection and a short
GPU smoke test when a GPU host is available.

`trtvideo.runtime.buffers` defines the shared CUDA Array Interface and DLPack
structural types without importing native libraries. The buffer interfaces
follow the [CUDA Array Interface](https://nvidia.github.io/numba-cuda/user/cuda_array_interface.html)
and [DLPack](https://data-apis.org/array-api/latest/design_topics/data_interchange.html)
contracts. The declarations cover the dense device buffers used here; for
example, masked arrays and empty-array null pointers are not modeled.
The codec stub likewise refers to the production `NvencPacket` typed dictionary.
Both contract modules are importable without a native SDK. Keeping a single
definition means a change to the packet or buffer is checked at its consumers;
these stubs are not intended for use outside this checkout.

## Scope And Maintenance

- Declare only verified members and overloads that callers need. Unsupported
  members intentionally cause errors; there is no blanket `__getattr__ -> Any`.
- CUDA runtime, driver and NVRTC calls return tuples beginning with
  `cudaError_t`, `CUresult` and `nvrtcResult`, respectively. Keep the remaining
  types intact: a module, stream, event and device allocation are not
  interchangeable. The HDR launch declaration covers the argument-array
  address form used by the processor, not every vendor overload.
- TensorRT declarations cover inference and the engine builder: network/parser,
  builder config, optimization profiles, timing caches, and serialized buffers.
  Object creation can fail; callers must narrow `None` before accessing these
  objects. Shapes remain runtime-validated integers, not a statically proven NCHW
  layout. `set_shape` returns `None` or raises `ValueError`; adding a profile
  returns its index or `-1`. Do not assume these APIs all return booleans.
- CV-CUDA declarations cover tensor allocation, CUDA-buffer export, streams, and
  the three conversion operators used in the pipeline. They omit image batches,
  unused dtypes, and overloads not exercised by this project.
- Codec declarations cover the threaded and sequential device-memory decoders and GPU encoder
  input used here. Encoder option dictionaries remain dynamically validated by
  the vendor API; static typing of `**kwargs` does not validate option names.
- `make typecheck-runtime` also runs mypy's `stubtest` against the installed CUDA
  driver, runtime and NVRTC Python bindings, without initializing a device.
  It checks the **declared** members and introspectable call signatures, not
  the entire SDK, Cython class layout or native return values. The allowlist
  covers only four unused constructors. On upgrades, review changed signatures
  rather than widening the allowlist. TensorRT, PyNvVideoCodec and CV-CUDA
  still need a separate signature review; remove local declarations when
  vendor typings provide the same guarantees.

Run `make typecheck-contracts` to verify concrete inferred return types and
rejection of representative invalid calls at project/native boundaries. Keep
these probes focused on loss of type information (especially `Any`), buffer and
stream contracts, and nullable native results, rather than testing every SDK
argument. The same tests run in the full audit and CI without importing GPU
libraries. These tests guard typing coverage, not the numerical correctness or
binary compatibility of the native implementation.
