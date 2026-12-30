(() => {
  'use strict';

  // Zero-gutter floating overlay scrollbar for the document viewport.
  // Eliminates the empty 10px gutter on short pages and prevents any
  // horizontal layout shift when content grows past the viewport height.
  function initOverlayScrollbar() {
    if (!document.body || document.querySelector('.overlay-scrollbar')) return;

    const track = document.createElement('div');
    track.className = 'overlay-scrollbar';
    track.setAttribute('aria-hidden', 'true');

    const thumb = document.createElement('div');
    thumb.className = 'overlay-scrollbar-thumb';
    track.appendChild(thumb);
    document.body.appendChild(track);

    let rafId = 0;
    let dragging = false;
    let dragStartY = 0;
    let dragStartScroll = 0;

    function metrics() {
      const root = document.documentElement;
      const viewH = window.innerHeight || root.clientHeight;
      const scrollH = Math.max(root.scrollHeight, document.body.scrollHeight);
      const maxScroll = Math.max(0, scrollH - viewH);
      const modalOpen = root.classList.contains('modal-open');
      return { viewH, scrollH, maxScroll, modalOpen };
    }

    function update() {
      rafId = 0;
      const { viewH, scrollH, maxScroll, modalOpen } = metrics();
      if (maxScroll <= 1 || modalOpen) {
        track.classList.remove('is-scrollable');
        thumb.style.height = '0px';
        thumb.style.transform = 'translateY(0px)';
        return;
      }
      const pad = 2;
      const trackH = Math.max(0, viewH - pad * 2);
      const ratio = viewH / scrollH;
      const thumbH = Math.min(trackH, Math.max(36, Math.round(trackH * ratio)));
      const maxTop = Math.max(0, trackH - thumbH);
      const scrollY = Math.min(maxScroll, Math.max(0, window.scrollY || document.documentElement.scrollTop));
      const top = pad + (maxScroll > 0 ? (scrollY / maxScroll) * maxTop : 0);

      track.classList.add('is-scrollable');
      thumb.style.height = `${thumbH}px`;
      thumb.style.transform = `translateY(${top.toFixed(1)}px)`;
    }

    function schedule() {
      if (!rafId) rafId = window.requestAnimationFrame(update);
    }

    thumb.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      const { maxScroll } = metrics();
      if (maxScroll <= 1) return;
      e.preventDefault();
      e.stopPropagation();
      dragging = true;
      dragStartY = e.clientY;
      dragStartScroll = window.scrollY || document.documentElement.scrollTop;
      track.classList.add('is-dragging');
      thumb.setPointerCapture?.(e.pointerId);
    });

    window.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const { viewH, scrollH, maxScroll } = metrics();
      const pad = 2;
      const trackH = Math.max(1, viewH - pad * 2);
      const thumbH = Math.min(trackH, Math.max(36, Math.round(trackH * (viewH / scrollH))));
      const maxTop = Math.max(1, trackH - thumbH);
      const deltaY = e.clientY - dragStartY;
      const next = dragStartScroll + (deltaY / maxTop) * maxScroll;
      window.scrollTo({ top: Math.max(0, Math.min(maxScroll, next)), behavior: 'auto' });
    });

    function endDrag(e) {
      if (!dragging) return;
      dragging = false;
      track.classList.remove('is-dragging');
      if (e?.pointerId != null) {
        try { thumb.releasePointerCapture?.(e.pointerId); } catch (_) {}
      }
    }
    window.addEventListener('pointerup', endDrag);
    window.addEventListener('pointercancel', endDrag);

    track.addEventListener('pointerdown', (e) => {
      if (e.target === thumb || e.button !== 0) return;
      const { viewH, maxScroll } = metrics();
      if (maxScroll <= 1) return;
      const rect = thumb.getBoundingClientRect();
      const dir = e.clientY < rect.top ? -1 : 1;
      window.scrollBy({ top: dir * viewH * 0.85, behavior: 'auto' });
    });

    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule, { passive: true });
    window.addEventListener('load', schedule);

    if (typeof ResizeObserver === 'function') {
      const ro = new ResizeObserver(schedule);
      ro.observe(document.documentElement);
      ro.observe(document.body);
    }
    if (typeof MutationObserver === 'function') {
      const mo = new MutationObserver(schedule);
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'style'] });
      mo.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['class', 'hidden', 'open'] });
    }

    schedule();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initOverlayScrollbar, { once: true });
  } else {
    initOverlayScrollbar();
  }
})();
