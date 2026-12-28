# Textbook-Scanner v1.4.2

## Fixes
- **Flagged counter spacing:** The zero-jitter count slot added in v1.4.1 could leave a visible gap inside **Flagged ( 0 )**. It now uses an invisible stacked copy of the widest label to reserve width, so **Flagged (0)** and the included-pages pill keep normal tight spacing around their digits while still holding a constant width as counts cross 0 → 10 → 100.
