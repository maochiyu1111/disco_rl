#!/usr/bin/env bash
set -e

echo "=== GPU & Driver ==="
nvidia-smi || true

echo -e "\n=== IB devices ==="
ibv_devinfo | egrep 'hca_id|fw_ver|node_guid' || echo "No IB?"

echo -e "\n=== nvidia-peermem / nv_peer_mem ==="
lsmod | egrep 'nvidia_peermem|nv_peer_mem' || echo "nvidia-peermem not loaded"

echo -e "\n=== PCIe Topology (expect PIX/PHB) ==="
nvidia-smi topo -m || true

echo -e "\n=== NCCL env (suggested) ==="
cat <<EOF
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export NCCL_IB_GDR_LEVEL=2
export NCCL_SOCKET_IFNAME=eth0   # or ib0/ensX
export NCCL_IB_HCA=mlx5_0,mlx5_1 # adapt to your HCAs
EOF


 "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "PYTHONUNBUFFERED": "1",
                "NCCL_IB_DISABLE" : "1" ,    # 强制禁用 RDMA
                "NCCL_NET" : "Socket" ,      # 强制走 TCP
                "NCCL_COLLNET_ENABLE" : "0" ,# 关 SHARP/CollNet 等 IB 相关
                "NCCL_SHARP_DISABLE" : "1",