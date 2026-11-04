# OOD / uncertainty: progress

## 2026-11-04
- Branch `exp/ood-spie` made off master.
- Read the student's code (both repos) and wrote her protocol, the fairness issues of the
  short paper, and our protocol decisions (`README.md`).
- Found that the shipped IGNITE `validation_fold`s are ROI-level (46/48 train patients span
  several folds), and that fold 0's training does contain Muscle (one patient): fixed the
  repo-wide notes. A new patient-level split is task 1 (`roadmap.md`).
- No experiments run yet.
