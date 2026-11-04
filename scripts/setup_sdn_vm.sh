#!/usr/bin/env bash
# Provision an Ubuntu 22.04+ VM for the SDN prototype (Mininet + OVS + Ryu).
# Run from the repository root:
#     bash scripts/setup_sdn_vm.sh
set -euo pipefail

echo "== system packages =="
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    mininet openvswitch-switch openvswitch-common \
    python3-pip python3-venv git iproute2 iputils-ping net-tools

echo "== python dependencies =="
# Pinned: Ryu 4.34 is incompatible with eventlet >= 0.36.
python3 -m pip install --user -r requirements-sdn.txt
python3 -m pip install --user -r requirements.txt

echo "== openvswitch =="
sudo systemctl enable --now openvswitch-switch || true
sudo ovs-vsctl show || true

echo
echo "Setup complete. Verify the base stack with:"
echo "    sudo mn --test pingall"
echo "Then start the controller (terminal 1) and run an experiment (terminal 2):"
echo "    PYTHONPATH=. ryu-manager src/sdn/ryu_app.py"
echo "    python3 scripts/run_experiments.py --detector model"
