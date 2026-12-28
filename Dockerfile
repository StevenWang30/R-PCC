# R-PCC (ICRA 2022): range image-based point cloud compression, headless demo.
#
# Build:  docker build -t rpcc:demo .
# Demo:   docker run --rm --init --gpus all rpcc:demo
#         (bundled KITTI scan: compress, decompress and measure from the files on disk, about 3 minutes)
# KITTI:  python3 docker/fetch_data.py . <data>          # 109 test frames, 232 MB of downloads
#         docker run --rm --init --gpus all -u $(id -u):$(id -g) -v <data>:/data:ro -v <out>:/out \
#             -e OUT_DIR=/out rpcc:demo python docker/evaluate.py --data /data
# An NVIDIA GPU is required: farthest point sampling is a CUDA operator, also with --cpu.

FROM ubuntu:20.04 AS base
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \
        libgl1 libgomp1 libglib2.0-0 libx11-6 libusb-1.0-0 && rm -rf /var/lib/apt/lists/*

FROM base AS deps
# torch 1.10 is the last release line with THC/THC.h, used by ops/fps/src/sampling.cpp (cu113 also supports RTX 30 GPUs);
# scipy < 1.9 keeps cKDTree.query(n_jobs=...), numpy < 1.24 keeps np.bool.
RUN ln -s /usr/bin/python3 /usr/local/bin/python \
    && pip3 install --no-cache-dir torch==1.10.2+cu113 -f https://download.pytorch.org/whl/torch_stable.html \
    && pip3 install --no-cache-dir numpy==1.21.6 scipy==1.7.3 numba==0.55.2 open3d==0.13.0 \
        easydict==1.9 pyyaml==6.0.1 tqdm==4.64.1 ipython==7.34.0 imageio==2.22.4 matplotlib==3.5.3 \
        pybind11==2.9.2 ninja==1.10.2.4 tensorboardX==2.5.1 "protobuf<4" "setuptools<60"

FROM deps AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential python3-dev cmake git gnupg curl ca-certificates \
    && curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/3bf863cc.pub \
        | gpg --dearmor -o /usr/share/keyrings/cuda.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/ /" \
        > /etc/apt/sources.list.d/cuda.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        cuda-nvcc-11-3 cuda-cudart-dev-11-3 libcublas-dev-11-3 libcusparse-dev-11-3
ENV CUDA_HOME=/usr/local/cuda-11.3 TORCH_CUDA_ARCH_LIST="6.1;7.5;8.0;8.6" MAX_JOBS=2
# Draco, the baseline of the paper that is quick to build
RUN git clone -q --depth 1 -b 1.4.1 https://github.com/google/draco /tmp/draco \
    && cmake -S /tmp/draco -B /tmp/draco/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /tmp/draco/build -j2 --target draco_encoder draco_decoder \
    && cp -L /tmp/draco/build/draco_encoder /tmp/draco/build/draco_decoder /usr/local/bin/
# header needed by ATen/cuda/CUDAContext.h
RUN apt-get install -y --no-install-recommends libcusolver-dev-11-3
RUN pip3 install --no-cache-dir lz4==0.7.0
COPY . /opt/R-PCC
# the ChamferDistancePytorch submodule at the commit recorded by the repository
RUN rm -rf /opt/R-PCC/utils/ChamferDistancePytorch \
    && git clone -q https://github.com/ThibaultGROUEIX/ChamferDistancePytorch /opt/R-PCC/utils/ChamferDistancePytorch \
    && git -C /opt/R-PCC/utils/ChamferDistancePytorch checkout -q 364c03c4ec5febc1e21068ffac362eca4a8f61d9
WORKDIR /opt/R-PCC
RUN python setup.py develop && cd utils/ChamferDistancePytorch/chamfer3D && python ./setup.py install \
    && rm -rf /opt/R-PCC/build build

FROM base
RUN ln -s /usr/bin/python3 /usr/local/bin/python
COPY --from=build /usr/local/lib/python3.8/dist-packages /usr/local/lib/python3.8/dist-packages
COPY --from=build /usr/local/bin/draco_encoder /usr/local/bin/draco_decoder /usr/local/bin/
COPY --from=build /opt/R-PCC /opt/R-PCC
WORKDIR /opt/R-PCC
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HOME=/tmp
USER 1000
CMD ["python", "docker/evaluate.py"]
