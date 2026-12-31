# Roadmap (closed)

**CONCLUDED — RESEARCH PROTOTYPE**, 31 December 2026. Nothing further is planned. Conditions for reopening are in the
[final report](../FINAL_REPORT.md#13-verdict).

| Stage | State |
|---|---|
| EXP-01 Baseline and feasibility | Done; pivot accepted |
| EXP-02 Minimal synthesis runtime | Done |
| EXP-03 Automatic discovery | Done. Recommended PIVOT |
| EXP-04A Persistent computation | Done. Recommended STOP, accepted |
| Later stages | Cancelled |

The condition set for further engine work was never met: one outside user's job over changing rows (covariance,
regression) has been measured on CPU, alongside SystemDS.

**Kill test:** on a workload from a real outside user, beat an exact cache by at least 20% end to end with
planning included, and either beat SystemDS/LIMA or run where it cannot. Otherwise stop.
