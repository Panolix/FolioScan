# Textbook-Scanner v1.4.3

## Camera capture & live hand guard
- **Bundled fuji-tether 1.1.5:** live camera analysis now rejects the false “Hand in frame” warnings from thin-paper bleed-through / directional LED falloff at page corners, warm shaded printed page corners, and lighting/exposure shifts. Real fingers, sleeves, gloves and motion still block (verified live on X-T5).
- **Visible hand evidence:** the capture preview draws dashed coral hand/occluder boxes with their `source · confidence` while the Hand check warns; hovering the Hand status row shows the hand source, confidence and box count.
- **Save debug frame:** new button in the Camera capture actions (and `POST /api/capture/debug-snapshot`) saves the current preview frame + analysis/overlay JSON to `FUJI_TETHER_HAND_DEBUG_DIR` or `<data>/debug/hand_guard` — no capture originals or folders are modified.
- **Better page outline:** cast drop shadows along page edges are trimmed from the colour-edge refit, and “Cut off at edge” now verifies that paper/cover pixels actually reach the frame border instead of trusting a shadow-dragged quad corner.
- **Palm second opinion:** when a dark-occluder heuristic fires without a full-frame palm detection, a localized crop around the evidence box is checked at higher effective resolution; telemetry exposes `model_ran`.
- **Tests:** bundled capture UI tests (18) pass, inline JS `node --check` clean; fuji-tether 1.1.5 passes 595 tests.
