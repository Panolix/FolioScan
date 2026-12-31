# FolioScan 1.5.3

- **Bundled `fuji-tether 1.1.10`:** brings crash-safe settings persistence (fsync before atomic replace), Windows session-ledger replace retries, cleaner retry after a cancelled camera auto-connect, atomic capture-folder rollback on rejected engine configuration, top-level `CaptureUncertainError`/`AutofocusResult` exports, decimal labels for slow non-conventional shutter speeds, hyphenated capture-format aliases, worst-case per-color RAW white-level reporting, flat-field missing-source guards, fast-fail missing ONNX model checks, and detached folder-open launches. No camera API names or capture semantics changed.
- **Packaging:** the bundled wheel, dependency pin and `uv.lock` are synced to `fuji_tether-1.1.10-py3-none-any.whl`; third-party notices updated accordingly.
