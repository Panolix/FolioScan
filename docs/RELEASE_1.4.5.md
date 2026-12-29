# Textbook-Scanner v1.4.5

## Camera hand guard and auto-capture fixes (fuji-tether 1.1.7)
- **Auto-capture starts only after the first manual capture:** arming the toggle no longer fires on a page that was already staged; take the first manual frame to seed the session, then page turns capture automatically.
- **No more LED-hotspot “Hand in frame”:** the boundary/edge occluder rejects bright-neutral desk and LED reflections above the spread while still catching fingers gripping page edges.
- **Fewer false hand warnings on illustrations:** palm detections now need local, page-relative skin support; tiny interior illustration hits and stale tracks from the previous page are dropped, and hand history resets after a page turn settles.
- **Light and focus guards tuned for real books:** coloured covers and mild lamp gradients on illustrated spreads no longer warn “Shadow”; sparse sharp pages and spreads with uneven content detail stay Sharp; blank end-paper spreads no longer stall auto-capture.
- **Wi-Fi resilience:** a partial raw-PTP container read gets a short grace window instead of immediately desynchronising the live stream.
- **Bundled fuji-tether 1.1.7** with updated third-party notices; capture UI, hand overlay boxes and “Save debug frame” are unchanged from 1.4.4.
