# FolioScan 1.5.7

- **Custom dropdown synchronization:** wrapped `HTMLSelectElement` `value` and `selectedIndex` setters in `custom-select.js` (delegating to the prototype descriptors internally) so programmatic updates always keep the trigger label and open menu in sync, and extended the `MutationObserver` attribute filter to watch `hidden` alongside `disabled`.
- **Dropdown typeahead navigation:** added 500 ms buffered character typeahead inside open `.csd-menu` popovers to jump focus straight to the first matching enabled option.
- **Row menu keyboard parity:** added `Escape` close-with-focus-restore and `ArrowDown`/`ArrowUp` item cycling for open `details.row-menu` popovers in `app.js` (outside inputs and when the review modal is closed).
- **Focus, hover and menu polish:** softened `:focus-visible` rings on `.icon-btn` and `.csd-trigger`, removed popover entrance animation and option/item press scale transforms for instant response, and added matching `:focus-visible` and selected-option hover/focus highlights across `.row-menu-item` and `.csd-option`.
