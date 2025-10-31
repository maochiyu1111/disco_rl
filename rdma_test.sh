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
