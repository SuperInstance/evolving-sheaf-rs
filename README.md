# evolving-sheaf-rs

[![License](https://img.shields.io/badge/license-MIT-blue)] [![SuperInstance](https://img.shields.io/badge/SuperInstance-Fleet-purple)] [![GitHub](https://img.shields.io/badge/GitHub-SuperInstance-lightgrey)]



---

## What it computes

A weighted graph Laplacian in which each edge has weight `(R(flow) * w)^2`, its eigenvalues, and how the spectral gap moves over time. The "restriction map" `R` is one number per edge, so this is the scalar case of a sheaf Laplacian; vector-valued stalks are not supported.

`lambda1` is the second smallest eigenvalue (0 for a graph in pieces) and `lambda2` the third. A "phase transition" is a point where the gap turns from rising to falling or back. An edge naming a missing vertex, a non-finite weight or a graph with fewer than two vertices gives NaN ("not known").

## Quick Start

```rust
use evolving_sheaf::{compute_spectrum, flow_constant, Graph, SheafConfig};

let sp = compute_spectrum(&Graph::cycle(4), &SheafConfig::default(), flow_constant, 0.0);
assert!((sp.lambda1 - 2.0).abs() < 1e-9);
```

## Install

```bash
cargo add evolving-sheaf
```

Published versions are listed on crates.io (see crates.io).

## Version history

See [CHANGELOG.md](CHANGELOG.md).

## About

Part of the [SuperInstance](https://github.com/SuperInstance) fleet ecosystem — a distributed cognitive agent orchestration platform built across ARM64 and x86_64 clusters.

### Related Fleet Repos

- [⏱️ tminus-dispatcher](https://github.com/SuperInstance/tminus-dispatcher) — Temporal heartbeat for agent coordination
- [🔌 tminus-client](https://github.com/SuperInstance/tminus-client) — Client SDK + CLI
- [🌉 fleet-bridge](https://github.com/SuperInstance/fleet-bridge) — A2A dual-transport communication
- [🎼 symphony-runtime](https://github.com/SuperInstance/symphony-runtime) — Cognitive orchestration grammar
- [🧠 composite-headspace](https://github.com/SuperInstance/composite-headspace) — Dual-shell parallel reasoning
- [📡 i2i-bottle-agent](https://github.com/SuperInstance/i2i-bottle-agent) — Inter-agent bottle protocol
- [🧮 constraint-tminus-bridge](https://github.com/SuperInstance/constraint-tminus-bridge) — Constraint networks for agent alignment
- [🎻 symphony-orchestrator](https://github.com/SuperInstance/symphony-orchestrator) — Full stack orchestrator

## License

MIT

---

*🦀 Part of the **SuperInstance Fleet** — The crab inherits the shell. The forge shapes the steel.*
