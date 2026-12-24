# Roadmap

| Stage | State |
|---|---|
| EXP-01 Baseline and feasibility | Done; pivot accepted |
| EXP-02 Minimal synthesis runtime | Done, awaiting review |
| EXP-03 | **Blocked on review of EXP-02** |
| Later stages | Not started |

Proposed next, if approved: statistics over blocks of rows (folds, deletions, windows), then automatic capture of ordinary
PyTorch code. The general-purpose synthesis engine remains the long-term direction.

**Kill test:** on a workload from a real outside user, beat an exact cache by at least 20% end to end with
planning included, and either beat SystemDS/LIMA or run where it cannot. Otherwise stop.
