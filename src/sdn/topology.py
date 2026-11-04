"""Mininet topology builder for the isolated single-switch testbed.

Layout (see configs/sdn.yaml):
    h1 (10.0.0.1, client)  ---\
    h2 (10.0.0.2, server)  ---- s1 (OVS) ---- Ryu remote controller c0:6653
    h3 (10.0.0.3, attacker)---/

Mininet/OVS are Linux-only; imports happen inside functions so the rest of
the repository (and its tests) stay importable on any platform.
"""
from __future__ import annotations

from typing import Any

from src.config import load_config


def _require_mininet() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from mininet.link import TCLink
        from mininet.net import Mininet
        from mininet.node import OVSKernelSwitch, RemoteController
        from mininet.log import setLogLevel
    except ImportError as exc:  # pragma: no cover - Linux lab only
        raise RuntimeError(
            "Mininet is not installed — run this on the Ubuntu SDN VM "
            "(see docs/DEMO.md / README quickstart)."
        ) from exc
    return Mininet, OVSKernelSwitch, RemoteController, TCLink, setLogLevel


def build_net(cfg: dict[str, Any] | None = None) -> Any:
    """Create and return a configured (not yet started) Mininet network."""
    cfg = cfg or load_config("sdn")
    topo_cfg = cfg["topology"]
    Mininet, OVSKernelSwitch, RemoteController, TCLink, setLogLevel = _require_mininet()
    setLogLevel("info")

    net = Mininet(
        controller=None,
        switch=OVSKernelSwitch,
        link=TCLink,
        autoSetMacs=True,
    )
    c0 = net.addController(
        RemoteController(
            topo_cfg["controller_host"],
            ip="127.0.0.1",
            port=int(topo_cfg["controller_port"]),
        )
    )
    s1 = net.addSwitch(topo_cfg["switch"], protocols="OpenFlow13")
    h1 = net.addHost(topo_cfg["client"]["name"], ip=topo_cfg["client"]["ip"])
    h2 = net.addHost(topo_cfg["server"]["name"], ip=topo_cfg["server"]["ip"])
    h3 = net.addHost(topo_cfg["attacker"]["name"], ip=topo_cfg["attacker"]["ip"])
    for host in (h1, h2, h3):
        net.addLink(host, s1)
    net.build()
    for controller in net.controllers:
        controller.start()
    s1.start([])
    return net


def main() -> None:  # pragma: no cover - interactive lab entry point
    net = build_net()
    try:
        from mininet.cli import CLI

        CLI(net)  # manual playground; Ctrl-D or `exit` shuts everything down
    finally:
        net.stop()


if __name__ == "__main__":  # pragma: no cover
    main()
