# Textbook-Scanner v1.4.4

## Camera hand guard fixes (fuji-tether 1.1.6)
- **No more false `model_palm` on printed books/covers:** palm-only detections now require most of their box on the actual page, and low-score palm hits need two consecutive frames before blocking (confirmed handpose boxes stay exempt). The red workbook cover no longer flickers “Hand in frame”.
- **Thumb holding a page edge is now caught:** a thick skin-core rescue pass detects thumbs/fingers merged with warm shaded/printed page margins, preventing auto-capture from firing while a hand pins the page edge.
- **Bundled fuji-tether 1.1.6** with updated third-party notices; capture UI, hand overlay boxes, hand-source tooltip and “Save debug frame” unchanged from 1.4.3.
