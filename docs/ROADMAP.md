# Roadmap

| Stage | State |
|---|---|
| EXP-01 Baseline and feasibility | Done; pivot accepted |
| EXP-02 Minimal synthesis runtime | Done |
| EXP-03 Automatic discovery | Done, awaiting review. Recommends PIVOT |
| Later stages | Not started |

Proposed next, if approved: no EXP-04 engine work until one outside user's job over changing rows (covariance, regression) has been
measured on CPU, alongside SystemDS.

**Kill test:** on a workload from a real outside user, beat an exact cache by at least 20% end to end with
planning included, and either beat SystemDS/LIMA or run where it cannot. Otherwise stop.
