# Release and device acceptance

Software release acceptance requires green CI, clean build artifacts, a successful
wheel installation, secret and large-file checks, and reproducible checksums.

Every physical installation additionally requires camera calibration, model and
dataset licensing, serial fault injection, stale-command behavior, hardware E-stop,
mechanical limits, power-loss recovery, latency measurements, thermal soak, and a
signed record tied to hardware serial numbers and the software version.

The detailed operational checklist is currently maintained in
[Chinese](zh-CN/ACCEPTANCE.md). A failed or missing physical check blocks claims
that a hardware combination is safe or production-validated.
