# Textbook-Scanner v1.4.6

## Fix: deep page-edge shadow no longer triggers “Hand in frame” (fuji-tether 1.1.8)
- **Lifted page bottom-edge shadow:** on the X-T5 sphinx spread, the near-black gap/shadow under the slightly lifted page edge was accepted as an edge occluder and blocked auto-capture. The boundary guard now treats very dark components as shadow unless they protrude from the page edge or are thicker than a page-shadow strip, while real fingers/gloves still block.
- **Bundled fuji-tether 1.1.8** with updated third-party notices; no UI changes.
