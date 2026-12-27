# Textbook Scanner 1.2.12

CI test stability patch for `v1.2.11` (all `v1.2.11` glare, review badge, OCR cleanup, and audit fixes included):

- Fixed `test_cpu_thread_count_scales_and_respects_one_core` on 2-core Windows CI runners by mocking physical-core probes in the `os.cpu_count()` fallback assertion and testing physical-core clamping explicitly.
- Fixed `test_pastel_callout_box_is_not_treated_as_opaque_artwork` on Linux fallback fonts where the right-hand main column splits its top line while keeping both sides cleanly separated across the gutter.
