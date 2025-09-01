### What happened, what we tried, and what the problem is

- Problem observed
  - Running the longitudinal wrapper on full volumes produced near-empty per-VOI predictions and poor mean Dice (~0.12).
  - Running the same TorchScript model on pre-cropped VOIs (dataset B) via the standalone script produced high Dice (~0.9).

- Initial suspect: clickpoint coordinate interpretation
  - Wrapper’s VOI extraction auto-detected “voxel vs world” by a magnitude heuristic. Our JSON clickpoints are ALWAYS voxel indices.
  - The heuristic sometimes treated voxel coords as world coords, miscentering VOIs → bad predictions.
  - Fix applied: force voxel interpretation in `_extract_voi_from_point`, and in reconstruction use voxel indices directly for component-to-lesion ID assignment.

- Persistent discrepancy after that fix
  - Even with correct centers, wrapper still produced near-empty predictions, while the isolated script produced high Dice.
  - A/B showed: wrapper’s in-memory tensors (SimpleITK→NumPy→torch) → low Dice; exact same VOIs reloaded from disk via TorchIO → high Dice.

- Root cause of the discrepancy
  - In-memory tensors and TorchIO tensors differ in layout/orientation handling. The model effectively saw mis-ordered tensors in-memory but correct canonical layout when VOIs were reloaded via TorchIO.
  - Solution used: when debug saving is enabled, the wrapper reloads the saved VOIs through TorchIO (or equivalently converts in-memory tensors to TorchIO images) before calling `predict_longitudinal`. This restored per-VOI Dice (~0.9).

- New side effect: empty full-volume reconstruction
  - After fixing per-VOI inference, reconstruction logged:
    - “Prediction shape (128, 128, 64) doesn't match expected VOI size (64, 128, 128)”
  - `VolumeProcessor` expects predictions shaped exactly like `voi_size` (z,y,x). The TorchIO path returned arrays ordered (H,W,D).
  - Because of this mismatch, no VOIs were merged, so the final full-volume mask was empty.
  - Fix: reorder axes of each per-VOI prediction to match (z,y,x) before merging; then reconstruction merges correctly, preserves reference spacing/origin/direction, and applies component-to-lesion ID assignment.


