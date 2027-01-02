(() => {
  const modal = document.getElementById('preview-modal');
  const host = document.getElementById('preview-image-host');
  const stage = document.getElementById('preview-stage') || host;
  const spinner = document.getElementById('preview-spinner');
  const compareHoldBtn = document.getElementById('compare-hold-btn');
  const zoomResetBtn = document.getElementById('zoom-reset-btn');
  const cropDetails = document.getElementById('crop-details');
  const splitDetails = document.getElementById('split-controls');
  const quadDetails = document.getElementById('quad-details');
  const sourceSelect = document.getElementById('preview-source');
  const zoom = document.getElementById('preview-zoom');
  const feedback = document.getElementById('review-feedback');
  const reason = document.getElementById('review-reason');
  const panel = document.getElementById('job-panel');
  const message = document.getElementById('job-message');
  const cancel = document.getElementById('cancel-job');
  const settingsForm = document.querySelector('.settings-form');
  const dirtyBadge = document.getElementById('settings-dirty-badge');
  const approveAllBtn = document.getElementById('approve-all-btn');
  const reduceGlareFlaggedBtn = document.getElementById('reduce-glare-flagged-btn');
  const cards = () => [...document.querySelectorAll('.page-card')];
  function syncModalScrollLock() {
    document.documentElement.classList.toggle('modal-open', Boolean(document.querySelector('dialog[open]')));
  }
  let currentCard = null, currentData = null, image = null, returnFocus = null;
  let cropOverlay = null, splitOverlay = null, quadOverlay = null, compareSavedSource = null;
  let quadCorners = [], quadAvailable = false;
  let viewToken = 0, filter = 'all', changing = false, busy = false, pageJobActive = false, settingsDirty = false;
  let activeJob = null, pollTimer = null, pageJobTimer = null, rotateTimer = null, pendingRotateTarget = null, retries = 0, pendingReload = false;
  const warnings = /low_|error|failed|mismatch|review|unavailable|pending|blur|glare_detected|glare_clipped/;
  function showWorkspaceTab(name) {
    document.querySelectorAll('[data-workspace-tab]').forEach(tab => {
      const active = tab.dataset.workspaceTab === name;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('[data-workspace-panel]').forEach(panel => {
      const active = panel.dataset.workspacePanel === name;
      if (active) {
        if (panel.id === 'step-setup') panel.open = true;
        panel.classList.remove('hidden');
      }
      panel.hidden = !active;
    });
  }
  const flagLabels = {
    glare_detected: 'Check glare',
    glare_clipped: 'Retake glare',
    low_edge_confidence: 'Check edges',
    dewarp_review: 'Check curve',
    orientation_review: 'Check rotation',
    orientation_unavailable: 'Check rotation',
    manual_pending: 'Edited',
    error: 'Page error',
    low_dpi: 'Low DPI',
    blurry: 'Soft / blurry',
    low_resolution: 'Low resolution',
    dewarp_failed: 'Curve check failed',
    edge_clip_review: 'Check clipped text'
  };

  function bakedRotation(flags) {
    for (const flag of (flags || [])) {
      if (flag.startsWith('manual_rotation:')) {
        const value = Number(flag.slice('manual_rotation:'.length));
        if ([0, 90, 180, 270].includes(value)) return value;
      }
    }
    return 0;
  }

  function rotationLabel(degrees) {
    const deg = ((Number(degrees) || 0) % 360 + 360) % 360;
    if (deg === 90) return '90° ↻';
    if (deg === 180) return '180°';
    if (deg === 270) return '90° ↺';
    return '0°';
  }

  function rotationTitle(degrees) {
    const deg = ((Number(degrees) || 0) % 360 + 360) % 360;
    if (deg === 90) return '90° clockwise';
    if (deg === 180) return '180°';
    if (deg === 270) return '90° counter-clockwise';
    return '0°';
  }

  function applyPreviewRotation() {
    if (!image || !currentData) return;
    const isWork = !sourceSelect || sourceSelect.value === 'work';
    const pending = currentData.flags?.includes('manual_pending');
    const delta = isWork && pending
      ? ((Number(currentData.rotation || 0) - bakedRotation(currentData.flags)) % 360 + 360) % 360
      : 0;
    image.classList.toggle('is-rotating', delta !== 0);
    image.style.transform = delta ? `rotate(${delta}deg)` : '';
  }

  function updateCardFromData(card, data) {
    if (!card || !data) return;
    const effectivelyExcluded = Boolean(data.excluded || data.reference);
    const ocrWarning = data.ocr_check?.warning;
    const warnFlags = (data.flags || []).filter(flag => warnings.test(flag));
    const shownWarns = !data.approved ? warnFlags : warnFlags.filter(flag => flag === 'error');
    card.dataset.attention = String(!effectivelyExcluded && !data.approved && (data.status === 'error' || ocrWarning === 'no_text' || ocrWarning === 'low_text' || warnFlags.length > 0));
    card.dataset.excluded = String(effectivelyExcluded);
    card.classList.toggle('is-excluded', effectivelyExcluded);
    if (data.images?.work) card.dataset.full = data.status === 'preprocessed' ? data.images.work : (data.images.source || data.images.work);
    if (data.images?.before) card.dataset.before = data.images.before;
    else delete card.dataset.before;
    const thumb = card.querySelector?.('img');
    if (thumb && data.images?.thumb) thumb.src = data.images.thumb;
    const meta = card.querySelector?.('.page-meta');
    if (!meta) return;
    meta.title = (data.flags || []).join(',');
    const parts = [];
    if (data.reference) {
      const b = document.createElement('span'); b.className = 'badge'; b.textContent = 'Reference page'; parts.push(b);
    } else if (data.excluded) {
      const b = document.createElement('span'); b.className = 'badge'; b.textContent = 'Excluded'; parts.push(b);
    } else if (data.approved) {
      const b = document.createElement('span'); b.className = 'badge badge-done'; b.textContent = 'Approved'; parts.push(b);
    }
    if (data.status && data.status !== 'preprocessed') {
      const b = document.createElement('span'); b.className = `badge badge-${data.status}`;
      b.textContent = data.status === 'preprocessed_with_errors' ? 'Needs review' : data.status.replaceAll('_', ' ');
      parts.push(b);
    }
    if (ocrWarning === 'no_text' || ocrWarning === 'low_text') {
      const f = document.createElement('span'); f.className = `flag${data.approved ? '' : ' flag-warn'}`;
      f.textContent = ocrWarning === 'no_text' ? 'No searchable text' : 'Little searchable text';
      parts.push(f);
    }
    if (shownWarns.length) {
      const wrap = document.createElement('div'); wrap.className = 'page-flags';
      for (const flag of shownWarns.slice(0, 2)) {
        const f = document.createElement('span'); f.className = 'flag flag-warn';
        f.textContent = flagLabels[flag] || flag.replaceAll('_', ' ');
        wrap.appendChild(f);
      }
      if (shownWarns.length > 2) {
        const f = document.createElement('span'); f.className = 'flag';
        f.textContent = `+${shownWarns.length - 2}`;
        wrap.appendChild(f);
      }
      parts.push(wrap);
    }
    meta.replaceChildren(...parts);
  }

  function setSettingsDirty(dirty) {
    settingsDirty = dirty;
    if (dirtyBadge) dirtyBadge.classList.toggle('hidden', !dirty);
  }
  settingsForm?.addEventListener('input', () => setSettingsDirty(true));
  settingsForm?.addEventListener('change', () => setSettingsDirty(true));

  async function responseJSON(response) {
    const contentType = response.headers.get('content-type') || '';
    let data = null;
    if (contentType.includes('application/json')) {
      try { data = await response.json(); } catch { data = null; }
    }
    if (!response.ok) {
      let detail = 'Request failed. Please try again.';
      if (data && typeof data.detail === 'string') detail = data.detail;
      else if (data && Array.isArray(data.detail)) detail = data.detail.map(item => item.msg).join('; ');
      else if (response.status) detail = `Request failed (${response.status}${response.statusText ? ` ${response.statusText}` : ''}). Please try again.`;
      throw new Error(detail);
    }
    if (data === null) throw new Error('The server returned an unexpected response. Please try again.');
    return data;
  }

  function smoothCloseDialog(dialog, afterClose) {
    if (!dialog || !dialog.open) return;
    if (dialog.classList.contains('is-closing')) return;
    dialog.classList.add('is-closing');
    window.setTimeout(() => {
      dialog.classList.remove('is-closing');
      if (dialog.open) dialog.close();
      syncModalScrollLock();
      afterClose?.();
    }, 160);
  }

  function filterPages() {
    const all = cards();
    let visible = 0;
    all.forEach(card => {
      const show = filter === 'all' || card.dataset.attention === 'true';
      card.classList.toggle('hidden', !show);
      if (show) visible++;
    });
    document.querySelectorAll('[data-page-filter]').forEach(button => {
      const active = button.dataset.pageFilter === filter;
      button.classList.toggle('is-selected', active);
      button.setAttribute('aria-pressed', String(active));
    });
    const flaggedCount = all.filter(card => card.dataset.attention === 'true').length;
    const count = document.querySelector('[data-count-flagged]');
    if (count) count.textContent = flaggedCount;
    if (approveAllBtn) approveAllBtn.classList.toggle('hidden', flaggedCount === 0);
    const included = document.querySelector('[data-count-included]');
    if (included) included.textContent = all.filter(card => card.dataset.excluded !== 'true').length;
    const empty = document.getElementById('filter-empty');
    if (empty) empty.classList.toggle('hidden', visible !== 0 || all.length === 0);
  }

  const syncRangeFill = (el) => {
    if (!el?.style?.setProperty) return;
    const min = Number(el.min || 0);
    const max = Number(el.max || 100);
    const val = Number(el.value || 0);
    const pct = max > min ? Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100)) : 0;
    el.style.setProperty('--fill', `${pct}%`);
  };

  function applyZoom() {
    if (!image || !zoom) return;
    const value = Number(zoom.value);
    syncRangeFill(zoom);
    if (stage && stage !== host) {
      stage.style.width = value === 100 ? 'auto' : `${value}%`;
    }
    image.style.width = value === 100 ? 'auto' : '100%';
    image.style.maxWidth = value === 100 ? '100%' : 'none';
    image.style.maxHeight = value === 100 ? '60vh' : 'none';
    syncOverlays();
  }

  function validQuadCorners(points) {
    if (!Array.isArray(points) || points.length !== 4) return false;
    let area2 = 0;
    for (let i = 0; i < 4; i++) {
      const a = points[i], b = points[(i + 1) % 4];
      area2 += a[0] * b[1] - b[0] * a[1];
    }
    if (Math.abs(area2) < 400) return false;
    const sign = Math.sign(area2);
    for (let i = 0; i < 4; i++) {
      const a = points[i], b = points[(i + 1) % 4], c = points[(i + 2) % 4];
      const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
      if (cross * sign <= 0.01) return false;
    }
    return true;
  }

  function renderQuadOverlay() {
    if (!quadOverlay || quadCorners.length !== 4) return;
    const path = quadOverlay.querySelector('.quad-shade');
    const polygon = quadOverlay.querySelector('.quad-outline');
    const handles = quadOverlay.querySelectorAll('.quad-handle');
    const pts = quadCorners.map(([x, y]) => [Number(x).toFixed(2), Number(y).toFixed(2)]);
    polygon.setAttribute('points', pts.map(p => `${p[0]},${p[1]}`).join(' '));
    const outline = pts.map((p, index) => `${index === 0 ? 'M' : 'L'} ${p[0]} ${p[1]}`).join(' ') + ' Z';
    path.setAttribute('d', `M 0 0 H 100 V 100 H 0 Z ${outline}`);
    handles.forEach((handle, index) => {
      const [x, y] = quadCorners[index];
      handle.style.left = `${x}%`;
      handle.style.top = `${y}%`;
    });
    const readout = document.getElementById('quad-readout');
    if (readout) {
      const labels = ['TL', 'TR', 'BR', 'BL'];
      readout.textContent = 'Corner positions: ' + pts.map((p, index) => `${labels[index]} ${p[0]}%, ${p[1]}%`).join(' · ');
    }
  }

  function syncOverlays() {
    if (cropOverlay) {
      const showCrop = Boolean(cropDetails?.open && currentData && sourceSelect?.value === 'source');
      cropOverlay.classList.toggle('hidden', !showCrop);
      if (showCrop) {
        const l = Math.max(0, Math.min(98, Number(document.getElementById('crop-left')?.value || 0)));
        const t = Math.max(0, Math.min(98, Number(document.getElementById('crop-top')?.value || 0)));
        const r = Math.max(l + 2, Math.min(100, Number(document.getElementById('crop-right')?.value || 100)));
        const b = Math.max(t + 2, Math.min(100, Number(document.getElementById('crop-bottom')?.value || 100)));
        cropOverlay.style.left = `${l}%`;
        cropOverlay.style.top = `${t}%`;
        cropOverlay.style.width = `${r - l}%`;
        cropOverlay.style.height = `${b - t}%`;
      }
    }
    if (splitOverlay) {
      const showSplit = Boolean(splitDetails?.open && currentData && currentData.side !== 'single' && sourceSelect?.value === 'camera');
      splitOverlay.classList.toggle('hidden', !showSplit);
      if (showSplit) {
        const pos = Math.max(5, Math.min(95, Number(document.getElementById('split-position')?.value || 50)));
        splitOverlay.style.left = `${pos}%`;
      }
    }
    if (quadOverlay) {
      const showQuad = Boolean(quadDetails?.open && currentData && sourceSelect?.value === 'camera' && quadAvailable && quadCorners.length === 4);
      quadOverlay.classList.toggle('hidden', !showQuad);
      if (showQuad) renderQuadOverlay();
    }
  }

  function ensureOverlays() {
    if (!stage || stage === host) return;
    if (!cropOverlay) {
      cropOverlay = document.createElement('div');
      cropOverlay.className = 'crop-overlay hidden';
      for (const edge of ['left', 'top', 'right', 'bottom']) {
        const handle = document.createElement('div');
        handle.className = `crop-handle crop-handle-${edge}`;
        handle.addEventListener('pointerdown', e => {
          e.preventDefault();
          handle.setPointerCapture(e.pointerId);
          const onMove = ev => {
            const rect = stage.getBoundingClientRect();
            if (!rect.width || !rect.height) return;
            const px = Math.max(0, Math.min(100, ((ev.clientX - rect.left) / rect.width) * 100));
            const py = Math.max(0, Math.min(100, ((ev.clientY - rect.top) / rect.height) * 100));
            const inpL = document.getElementById('crop-left');
            const inpR = document.getElementById('crop-right');
            const inpT = document.getElementById('crop-top');
            const inpB = document.getElementById('crop-bottom');
            if (edge === 'left') inpL.value = Math.min(Number(inpR.value) - 2, px).toFixed(1);
            if (edge === 'right') inpR.value = Math.max(Number(inpL.value) + 2, px).toFixed(1);
            if (edge === 'top') inpT.value = Math.min(Number(inpB.value) - 2, py).toFixed(1);
            if (edge === 'bottom') inpB.value = Math.max(Number(inpT.value) + 2, py).toFixed(1);
            syncOverlays();
          };
          const onUp = () => {
            handle.removeEventListener('pointermove', onMove);
            handle.removeEventListener('pointerup', onUp);
            handle.removeEventListener('pointercancel', onUp);
          };
          handle.addEventListener('pointermove', onMove);
          handle.addEventListener('pointerup', onUp);
          handle.addEventListener('pointercancel', onUp);
        });
        cropOverlay.appendChild(handle);
      }
    }
    if (!splitOverlay) {
      splitOverlay = document.createElement('div');
      splitOverlay.className = 'split-overlay hidden';
      splitOverlay.title = 'Drag fold line';
      splitOverlay.addEventListener('pointerdown', e => {
        e.preventDefault();
        splitOverlay.setPointerCapture(e.pointerId);
        const onMove = ev => {
          const rect = stage.getBoundingClientRect();
          if (!rect.width) return;
          const px = Math.max(5, Math.min(95, ((ev.clientX - rect.left) / rect.width) * 100));
          const inp = document.getElementById('split-position');
          if (inp) inp.value = (Math.round(px * 2) / 2).toFixed(1);
          syncOverlays();
        };
        const onUp = () => {
          splitOverlay.removeEventListener('pointermove', onMove);
          splitOverlay.removeEventListener('pointerup', onUp);
          splitOverlay.removeEventListener('pointercancel', onUp);
        };
        splitOverlay.addEventListener('pointermove', onMove);
        splitOverlay.addEventListener('pointerup', onUp);
        splitOverlay.addEventListener('pointercancel', onUp);
      });
    }
    if (!quadOverlay) {
      quadOverlay = document.createElement('div');
      quadOverlay.className = 'quad-overlay hidden';
      quadOverlay.innerHTML = '<svg class="quad-shape" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="quad-shade" fill-rule="evenodd"/><polygon class="quad-outline"/></svg>';
      const labels = ['Top-left corner', 'Top-right corner', 'Bottom-right corner', 'Bottom-left corner'];
      for (let index = 0; index < 4; index++) {
        const handle = document.createElement('div');
        handle.className = 'quad-handle';
        handle.dataset.corner = String(index);
        handle.title = `${labels[index]} — drag to the page corner`;
        handle.addEventListener('pointerdown', e => {
          e.preventDefault();
          e.stopPropagation();
          if (busy || changing || !quadAvailable) return;
          handle.setPointerCapture(e.pointerId);
          const onMove = ev => {
            const rect = stage.getBoundingClientRect();
            if (!rect.width || !rect.height) return;
            const px = Math.max(0, Math.min(100, ((ev.clientX - rect.left) / rect.width) * 100));
            const py = Math.max(0, Math.min(100, ((ev.clientY - rect.top) / rect.height) * 100));
            const proposed = quadCorners.map((point, i) => i === index ? [px, py] : point.slice());
            if (!validQuadCorners(proposed)) return;
            quadCorners = proposed;
            syncOverlays();
          };
          const onUp = () => {
            handle.removeEventListener('pointermove', onMove);
            handle.removeEventListener('pointerup', onUp);
            handle.removeEventListener('pointercancel', onUp);
          };
          handle.addEventListener('pointermove', onMove);
          handle.addEventListener('pointerup', onUp);
          handle.addEventListener('pointercancel', onUp);
        });
        quadOverlay.appendChild(handle);
      }
    }
    stage.append(cropOverlay, splitOverlay, quadOverlay);
    syncOverlays();
  }

  function setSource() {
    if (!image || !currentData) return;
    const url = currentData.images[sourceSelect.value] || currentData.images.source;
    if (image.dataset.loadedUrl !== url) {
      spinner?.classList.remove('hidden');
      image.dataset.loadedUrl = url;
      image.src = url;
    }
    image.alt = `Page ${currentData.page_no}, ${sourceSelect.selectedOptions[0].textContent}`;
    applyPreviewRotation();
    applyZoom();
  }

  function reviewButtons() {
    document.querySelectorAll('[data-review-edit]').forEach(button => {
      const edit = button.dataset.reviewEdit;
      const needsReadyWork = edit === 'approve' || edit === 'page-ocr';
      button.disabled = busy || changing || pageJobActive || !currentData ||
        (needsReadyWork && currentData.status !== 'preprocessed');
    });
    document.querySelectorAll('#quad-details [data-review-edit]').forEach(button => {
      button.disabled = busy || changing || pageJobActive || !currentData || !quadAvailable;
      if (button.dataset.reviewEdit === 'quad-reset') {
        button.disabled = button.disabled || !(currentData && Array.isArray(currentData.quad) && currentData.quad.length === 4);
      }
    });
  }

  function fillInspector(data) {
    currentData = data;
    document.getElementById('preview-title').textContent = `Page ${data.page_no} · ${data.name}`;
    const glareReduced = data.flags.includes('glare_reduced');
    const descriptions = {
      glare_detected: glareReduced
        ? 'Overhead glare detected and de-veiled. Inspect the result; retake only if highlights still look washed out.'
        : 'Possible overhead glare detected. Click “Reduce glare on this page” below (or change Glare reduction in Adjust) to de-veil it.',
      glare_clipped: glareReduced
        ? 'Clipped glare detected and partially de-veiled. Retake with the lamp or book angled away if detail is missing.'
        : 'Clipped glare detected; detail may be lost in bright highlights. Try “Reduce glare on this page” below or retake with the lamp angled away.',
      low_edge_confidence: 'Paper edges were uncertain; check the margins or save a manual crop.',
      low_resolution: 'The source has limited detail for its physical page size.',
      orientation_review: 'Orientation was uncertain. Check the image and rotate manually if needed.',
      orientation_unavailable: 'Automatic orientation needs Tesseract. Check the image manually.',
      dewarp_review: 'Curl correction was not accepted; the uncorrected image was kept.',
      manual_pending: 'Manual edits are saved but not processed yet.',
      error: 'Processing failed. Fix or explicitly exclude this page before creating a PDF.'
    };
    const explanations = data.flags.filter(flag => descriptions[flag]).map(flag => descriptions[flag]);
    if (data.dewarp?.status === 'review') explanations.push(data.dewarp.reason.replaceAll('_', ' '));
    if (data.ocr_check?.warning === 'no_text') explanations.push('No searchable text was found. Check whether this page is picture-only.');
    if (data.ocr_check?.warning === 'low_text') explanations.push('OCR found much less text than on most pages. Check for missed passages.');
    if (data.ocr_check?.used_before_curl) explanations.push('The published PDF uses the image before curl correction because it retained the expected phrases.');
    reason.textContent = explanations.join(' ') || 'No warnings detected. You only need to edit this page if something looks off.';
    const crop = data.crop || [0, 0, 1, 1];
    ['left', 'top', 'right', 'bottom'].forEach((key, index) => {
      document.getElementById(`crop-${key}`).value = Math.round(crop[index] * 1000) / 10;
    });
    const rotBadge = document.getElementById('rotation-badge');
    if (rotBadge) {
      const rot = ((Number(data.rotation || 0) % 360) + 360) % 360;
      const pending = data.flags?.includes('manual_pending');
      rotBadge.classList.toggle('hidden', rot === 0 && !pending);
      rotBadge.className = `badge${rot === 0 && !pending ? ' hidden' : ''}${pending ? ' badge-needs_preprocess' : ''}`;
      rotBadge.textContent = pending ? `${rotationLabel(rot)} (updating…)` : rotationLabel(rot);
      rotBadge.title = `Page rotated ${rotationTitle(rot)} from its rectified orientation`;
    }
    const splitInput = document.getElementById('split-position');
    if (splitInput) {
      splitInput.value = data.split !== null && data.split !== undefined
        ? (Math.round(Number(data.split) * 1000) / 10)
        : 50;
    }
    const quadSource = Array.isArray(data.quad) && data.quad.length === 4 ? data.quad : data.quad_auto;
    quadCorners = Array.isArray(quadSource) && quadSource.length === 4
      ? quadSource.map(point => [Number(point[0]) * 100, Number(point[1]) * 100])
      : [];
    quadAvailable = Boolean(data.images.camera && quadCorners.length === 4);
    document.getElementById('quad-unavailable')?.classList.toggle('hidden', quadAvailable);
    document.getElementById('expected-phrases').value = data.expected_phrases.join('\n');
    document.getElementById('page-curl').value = data.curl;
    const glareSelect = document.getElementById('page-glare');
    if (glareSelect) glareSelect.value = data.glare || 'inherit';
    const quickGlare = document.getElementById('quick-glare-actions');
    if (quickGlare) {
      const hasGlareFlag = data.flags.includes('glare_detected') || data.flags.includes('glare_clipped');
      quickGlare.classList.toggle('hidden', !hasGlareFlag || glareReduced);
    }
    const ocrTextBox = document.getElementById('preview-ocr-text');
    const ocrPanel = document.getElementById('ocr-text-panel');
    const ocrMeta = document.getElementById('page-ocr-meta');
    if (ocrMeta) {
      const mo = data.manual_ocr;
      if (mo && mo.fresh) {
        const conf = typeof mo.confidence === 'number' ? ` · ${Math.round(mo.confidence * 100)}% avg confidence` : '';
        const miss = mo.phrase_check?.missing_phrases?.length
          ? ` · ${mo.phrase_check.missing_phrases.length} missing expected phrase(s)`
          : '';
        ocrMeta.textContent = `Fresh page OCR (${mo.engine}${conf}${miss}). Rebuild PDF to bake this into the final PDF.`;
      } else if (mo && !mo.fresh) {
        ocrMeta.textContent = 'Previous per-page OCR is outdated after your image edit — re-run OCR or rebuild the PDF.';
      } else {
        ocrMeta.textContent = data.ocr_text
          ? 'Showing text from the published PDF.'
          : 'No searchable text yet — run OCR on this page or process the book.';
      }
    }
    if (ocrTextBox && ocrPanel) {
      const txt = (data.ocr_text || '').trim();
      ocrTextBox.textContent = txt || 'No searchable text extracted yet for this page.';
      ocrPanel.classList.toggle('hidden', data.excluded || data.reference);
    }
    document.getElementById('split-controls').classList.toggle('hidden', data.side === 'single');
    document.querySelector('[data-review-edit="exclude"]').textContent = data.excluded ? 'Include in PDF' : 'Exclude from PDF';
    sourceSelect.querySelector('[value="before"]').disabled = !data.images.before;
    sourceSelect.querySelector('[value="camera"]').disabled = !data.images.camera;
    if (compareHoldBtn) {
      const hasCompare = Boolean(data.images.before || data.images.camera);
      compareHoldBtn.classList.toggle('hidden', !hasCompare);
      compareHoldBtn.textContent = data.images.before ? 'Hold to compare before curve' : 'Hold to compare original';
    }
    applyPreviewRotation();
    syncOverlays();
    reviewButtons();
  }

  function defaultFeedback() {
    if (busy) return 'A job is running; previews are read-only until it finishes.';
    if (pageJobActive) return 'Finishing the previous page update…';
    return 'Corrections update this page right away. Original photos stay safe.';
  }

  async function runPageJob(endpoint, card, pageNo, options = {}, {label = 'Updating page…', refreshAllSiblings = false, showWork = false, doneMessage = 'Page updated. Approve when ready, or rebuild the PDF when finished reviewing.'} = {}) {
    if (pageJobTimer) { window.clearTimeout(pageJobTimer); pageJobTimer = null; }
    pageJobActive = true;
    reviewButtons();
    spinner?.classList.remove('hidden');
    if (feedback) feedback.textContent = label;
    const token = viewToken;
    const projectId = card.dataset.projectId;
    try {
      const started = await responseJSON(await fetch(endpoint, {
        method: 'POST',
        headers: options.body ? {'Content-Type': 'application/json'} : undefined,
        body: options.body ? JSON.stringify(options.body) : undefined,
      }));
      const jobId = started.job_id;
      const poll = async () => {
        try {
          const job = await responseJSON(await fetch(`/api/jobs/${jobId}`, {cache: 'no-store'}));
          if (modal?.open && currentCard === card && job.message && feedback) {
            feedback.textContent = job.message;
          }
          if (['done', 'error', 'cancelled'].includes(job.status)) {
            pageJobActive = false;
            spinner?.classList.add('hidden');
            if (job.status === 'done') {
              const fresh = await responseJSON(await fetch(`/api/projects/${projectId}/pages/${pageNo}`, {cache: 'no-store'}));
              updateCardFromData(card, fresh);
              if (refreshAllSiblings) {
                for (const otherCard of cards()) {
                  if (otherCard === card || otherCard.dataset.projectId !== projectId) continue;
                  const otherNo = Number(otherCard.dataset.pageNo);
                  if (Math.abs(otherNo - Number(pageNo)) <= 1) {
                    try {
                      const sib = await responseJSON(await fetch(`/api/projects/${projectId}/pages/${otherNo}`, {cache: 'no-store'}));
                      updateCardFromData(otherCard, sib);
                    } catch (_) {}
                  }
                }
              }
              showStaleOutput();
              filterPages();
              if (modal?.open && currentCard === card) {
                if (showWork && sourceSelect && fresh.status === 'preprocessed') sourceSelect.value = 'work';
                fillInspector(fresh);
                setSource();
                feedback.textContent = doneMessage;
              } else if (modal?.open && currentData && token !== viewToken && feedback) {
                feedback.textContent = defaultFeedback();
              }
            } else if (modal?.open && currentCard === card) {
              feedback.textContent = job.message || 'Page update failed. The previous image was kept.';
            }
            reviewButtons();
            return;
          }
          pageJobTimer = window.setTimeout(poll, 350);
        } catch (err) {
          pageJobActive = false;
          spinner?.classList.add('hidden');
          if (modal?.open && currentCard === card && feedback) feedback.textContent = err.message;
          reviewButtons();
        }
      };
      await poll();
    } catch (err) {
      pageJobActive = false;
      spinner?.classList.add('hidden');
      if (modal?.open && currentCard === card && feedback) feedback.textContent = err.message;
      reviewButtons();
    }
  }

  function schedulePageReprocess(card, pageNo, delayMs = 0) {
    if (rotateTimer) { window.clearTimeout(rotateTimer); rotateTimer = null; }
    pendingRotateTarget = {card, pageNo};
    const trigger = () => {
      rotateTimer = null;
      const target = pendingRotateTarget;
      pendingRotateTarget = null;
      if (!target || busy) return;
      runPageJob(
        `/api/projects/${target.card.dataset.projectId}/pages/${target.pageNo}/reprocess`,
        target.card,
        target.pageNo,
        {},
        {label: `Updating page ${target.pageNo}…`, showWork: true},
      );
    };
    if (delayMs > 0) rotateTimer = window.setTimeout(trigger, delayMs);
    else trigger();
  }

  function flushPendingRotation() {
    if (!(rotateTimer && pendingRotateTarget)) return;
    window.clearTimeout(rotateTimer);
    rotateTimer = null;
    const prev = pendingRotateTarget;
    pendingRotateTarget = null;
    runPageJob(
      `/api/projects/${prev.card.dataset.projectId}/pages/${prev.pageNo}/reprocess`,
      prev.card,
      prev.pageNo,
      {},
      {label: `Updating page ${prev.pageNo}…`, showWork: true},
    );
  }

  async function openCard(card) {
    flushPendingRotation();
    const token = ++viewToken;
    if (!modal.open) {
      returnFocus = document.activeElement;
      modal.showModal();
      syncModalScrollLock();
    }
    currentCard = card;
    currentData = null;
    compareSavedSource = null;
    compareHoldBtn?.classList.remove('compare-active');
    [cropDetails, splitDetails, quadDetails].forEach(details => { if (details) details.open = false; });
    document.getElementById('preview-title').textContent = card.dataset.title;
    feedback.textContent = 'Loading page details…';
    reason.textContent = '';
    spinner?.classList.remove('hidden');
    stage.replaceChildren();
    image = document.createElement('img');
    image.alt = card.dataset.title;
    image.addEventListener('load', () => { spinner?.classList.add('hidden'); syncOverlays(); });
    image.addEventListener('error', () => { spinner?.classList.add('hidden'); });
    image.dataset.loadedUrl = card.dataset.full;
    image.src = card.dataset.full;
    stage.appendChild(image);
    ensureOverlays();
    zoom.value = '100';
    syncRangeFill(zoom);
    sourceSelect.value = 'work';
    reviewButtons();
    try {
      const data = await responseJSON(await fetch(`/api/projects/${card.dataset.projectId}/pages/${card.dataset.pageNo}`, {cache: 'no-store'}));
      if (token !== viewToken || !modal.open) return;
      fillInspector(data);
      // Always open on the processed image: cropping, corner or split
      // details left open from a previous page must not replace the edited
      // result with the unedited source/camera image.
      sourceSelect.value = 'work';
      setSource();
      feedback.textContent = defaultFeedback();
    } catch (error) {
      if (token === viewToken) feedback.textContent = error.message;
    }
  }

  function closePreview() {
    if (!modal?.open) return;
    flushPendingRotation();
    ++viewToken;
    smoothCloseDialog(modal, () => {
      stage.replaceChildren();
      cropOverlay = null;
      splitOverlay = null;
      quadOverlay = null;
      quadCorners = [];
      quadAvailable = false;
      spinner?.classList.add('hidden');
      image = null;
      currentData = null;
      if (pendingReload) { window.location.reload(); return; }
      const target = returnFocus?.isConnected && !returnFocus.closest('.hidden') ? returnFocus :
        document.querySelector(`[data-page-filter="${filter}"]`);
      target?.focus();
    });
  }

  function navigate(direction) {
    const all = cards();
    if (!all.length) return;
    const start = all.indexOf(currentCard);
    const step = direction === 'previous' ? -1 : 1;
    for (let count = 1; count <= all.length; count++) {
      const card = all[(start + step * count + all.length) % all.length];
      if (direction === 'flagged' ? card.dataset.attention === 'true' : !card.classList.contains('hidden')) {
        openCard(card);
        return;
      }
    }
    feedback.textContent = 'No unresolved flagged pages remain.';
  }

  function showStaleOutput() {
    const hero = document.querySelector('.output-hero');
    const kicker = document.querySelector('.output-hero-kicker');
    if ((hero || kicker) && !document.getElementById('output-stale')) {
      const notice = document.createElement('span');
      notice.id = 'output-stale';
      notice.className = 'calibration-notice';
      notice.textContent = 'This PDF is from the previous run. Process again to apply your changes.';
      if (kicker) kicker.replaceChildren(notice);
      else hero?.prepend(notice);
      hero?.classList.remove('is-ready');
      hero?.classList.add('is-stale');
    }
  }

  async function editPage(action) {
    if (!currentData || busy || changing || pageJobActive) return;
    const card = currentCard;
    const pageNo = card.dataset.pageNo;
    const projectId = card.dataset.projectId;
    if (action === 'page-ocr') {
      const engine = document.getElementById('page-ocr-engine')?.value || null;
      await runPageJob(
        `/api/projects/${projectId}/pages/${pageNo}/ocr`,
        card,
        pageNo,
        {body: {engine}},
        {
          label: `Running OCR on page ${pageNo}…`,
          doneMessage: `OCR updated for page ${pageNo}. Rebuild the PDF to bake it into the final file.`,
        },
      );
      return;
    }
    let payload;
    const isGeometryEdit = [
      'rotate', 'rotate-ccw', 'rotate-180', 'crop', 'quad', 'quad-reset', 'reset', 'split'
    ].includes(action);
    if (
      isGeometryEdit &&
      currentData.manual_ocr &&
      currentData.manual_ocr.fresh &&
      !window.confirm('This page has fresh per-page OCR text. Changing its geometry will mark that OCR outdated until you re-run OCR or rebuild. Continue?')
    ) {
      return;
    }
    if (action === 'approve') payload = {approved: true};
    if (action === 'rotate') payload = {rotation: (currentData.rotation + 90) % 360};
    if (action === 'rotate-ccw') payload = {rotation: (currentData.rotation + 270) % 360};
    if (action === 'rotate-180') payload = {rotation: (currentData.rotation + 180) % 360};
    if (action === 'exclude') payload = {excluded: !currentData.excluded};
    if (action === 'reset') payload = {reset: true};
    if (action === 'up' || action === 'down') payload = {move: action};
    if (action === 'crop') payload = {crop: ['left','top','right','bottom'].map(key => Number(document.getElementById(`crop-${key}`).value) / 100)};
    if (action === 'quad') payload = {quad: quadCorners.map(([x, y]) => [Number(x) / 100, Number(y) / 100])};
    if (action === 'quad-reset') payload = {quad: null};
    if (action === 'split') payload = {split: Number(document.getElementById('split-position').value) / 100};
    if (action === 'phrases') payload = {expected_phrases: document.getElementById('expected-phrases').value.split('\n').filter(text => text.trim())};
    if (action === 'curl') payload = {curl: document.getElementById('page-curl').value};
    if (action === 'glare') payload = {glare: document.getElementById('page-glare').value};
    if (action === 'quick-glare') payload = {glare: 'on'};
    const token = viewToken;
    changing = true;
    reviewButtons();
    const pendingMessages = {
      rotate: 'Saving rotation…', 'rotate-ccw': 'Saving rotation…', 'rotate-180': 'Saving rotation…',
      crop: 'Saving crop…', quad: 'Saving corners…', 'quad-reset': 'Resetting corners…',
      split: 'Saving split position…', curl: 'Saving curl setting…', glare: 'Saving glare setting…', 'quick-glare': 'Enabling glare reduction…', reset: 'Resetting page edits…',
      phrases: 'Saving phrases…', approve: 'Saving approval…', exclude: 'Saving…',
    };
    if (pendingMessages[action] && feedback) feedback.textContent = pendingMessages[action];
    try {
      const data = await responseJSON(await fetch(`/api/projects/${projectId}/pages/${pageNo}`, {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
      }));
      updateCardFromData(card, data);
      if (action === 'up' || action === 'down') {
        const sibling = action === 'up' ? card.previousElementSibling : card.nextElementSibling;
        if (sibling?.classList.contains('page-card')) {
          card.parentNode.insertBefore(card, action === 'up' ? sibling : sibling.nextSibling);
        }
      }
      if (action !== 'approve') showStaleOutput();
      filterPages();
      if (token === viewToken && modal.open) {
        fillInspector(data);
        const isRotate = action === 'rotate' || action === 'rotate-ccw' || action === 'rotate-180';
        const isReprocess = ['crop', 'quad', 'quad-reset', 'curl', 'glare', 'quick-glare', 'reset'].includes(action);
        if (isRotate) {
          if (sourceSelect) sourceSelect.value = 'work';
          setSource();
          feedback.textContent = `Queued rotation ${rotationLabel(data.rotation)}. Updating page…`;
          schedulePageReprocess(card, pageNo, 450);
        } else if (isReprocess) {
          changing = false;
          await runPageJob(
            `/api/projects/${projectId}/pages/${pageNo}/reprocess`,
            card,
            pageNo,
            {},
            {label: `Updating page ${pageNo}…`, showWork: true},
          );
          return;
        } else if (action === 'split') {
          changing = false;
          await runPageJob(
            `/api/projects/${projectId}/pages/${pageNo}/resplit`,
            card,
            pageNo,
            {},
            {
              label: `Re-splitting spread for page ${pageNo}…`,
              refreshAllSiblings: true,
              showWork: true,
              doneMessage: 'Spread re-split and both pages updated. Rebuild the PDF when finished reviewing.',
            },
          );
          return;
        } else if (action === 'approve') {
          feedback.textContent = 'Image approved.';
        } else if (action === 'phrases') {
          feedback.textContent = 'Expected phrases saved. Re-run OCR on this page or rebuild the PDF to check them.';
        } else {
          feedback.textContent = 'Saved. Rebuild the PDF when finished reviewing.';
        }
      }
    } catch (error) {
      if (token === viewToken) feedback.textContent = error.message;
    } finally {
      changing = false;
      reviewButtons();
    }
  }

  function setBusy(value) {
    busy = value;
    document.querySelectorAll('[data-job-kind], [data-use-engine], .settings-form input, .settings-form select, .settings-form button, .calibration-upload input, .calibration-upload button').forEach(button => button.disabled = value);
    reviewButtons();
    cancel?.classList.toggle('hidden', !value);
    document.querySelector('.job-footer-row')?.classList.toggle('hidden', !value);
  }

  function setStatus(status) {
    const badge = document.getElementById('job-status');
    const labels = {
      done: 'Ready',
      running: 'Running',
      queued: 'Queued',
      error: 'Error',
      idle: 'Idle',
      cancelled: 'Cancelled',
      preprocessed: 'Preprocessed',
      preprocessed_with_errors: 'Needs review',
      needs_pdf: 'Needs PDF',
      needs_ocr: 'Needs OCR',
      needs_preprocess: 'Needs processing',
      needs_import: 'Needs import',
      pdf_built: 'PDF built',
      calibration_changed: 'Reference changed',
    };
    const fallbackLabel = status.replaceAll('_', ' ');
    if (badge) { badge.textContent = labels[status] || (fallbackLabel.charAt(0).toUpperCase() + fallbackLabel.slice(1)); badge.className = `badge badge-${status}`; }
    if (panel) {
      panel.classList.remove('hidden', 'is-running', 'is-queued', 'is-done', 'is-error', 'is-idle', 'is-cancelled');
      panel.classList.add(`is-${status}`);
    }
  }

  function timing(data) {
    const label = document.getElementById('job-timing');
    if (!label || !data.started_at) return;
    const elapsed = Math.max(0, Math.round(((data.finished_at ? Date.parse(data.finished_at) : Date.now()) - Date.parse(data.started_at)) / 1000));
    let text = `${Math.floor(elapsed / 60)}m ${elapsed % 60}s elapsed`;
    if (data.status === 'running' && data.progress > 10 && data.progress < 100) {
      const remaining = Math.round(elapsed * (100 - data.progress) / data.progress / 60);
      text += ` · roughly ${remaining < 1 ? 'under a minute' : `${remaining}m`} remaining`;
    }
    label.textContent = text;
  }

  async function pollJob() {
    if (!activeJob) return;
    try {
      const data = await responseJSON(await fetch(`/api/jobs/${activeJob}`, {cache: 'no-store'}));
      retries = 0;
      const progress = document.getElementById('job-progress');
      if (progress) progress.style.width = `${data.progress || 0}%`;
      if (message) message.textContent = data.message || '';
      const log = document.getElementById('job-log');
      if (log) { log.textContent = data.log || ''; log.scrollTop = log.scrollHeight; }
      if (cancel) { cancel.disabled = data.cancel_requested; cancel.textContent = data.cancel_requested ? 'Cancellation requested…' : 'Cancel safely'; }
      setStatus(data.status);
      timing(data);
      if (['done', 'error', 'cancelled'].includes(data.status)) {
        setBusy(false);
        if (['done', 'cancelled'].includes(data.status)) window.setTimeout(() => {
          if (modal?.open) { pendingReload = true; return; }
          window.location.reload();
        }, 400);
        return;
      }
      pollTimer = window.setTimeout(pollJob, 1000);
    } catch (error) {
      if (message) message.textContent = 'Connection interrupted. The job may still be running; reconnecting…';
      pollTimer = window.setTimeout(pollJob, Math.min(15000, 1000 * 2 ** Math.min(++retries, 4)));
    }
  }

  async function startJob(kind, projectId, force = false) {
    if (busy) return;
    let options = {method: 'POST'};
    let url = `/projects/${projectId}/jobs/${kind}`;
    if (force) url += '?force=true';
    let pendingSettings = null;
    if (['process', 'import', 'preprocess', 'pdf', 'ocr', 'compare'].includes(kind) && settingsForm && settingsDirty) {
      pendingSettings = new FormData(settingsForm);
    }
    const calibrationForm = document.querySelector('.calibration-upload');
    const calibrationFile = calibrationForm?.querySelector('input[type="file"]')?.files?.[0];
    let pendingCalibration = null;
    if (['process', 'preprocess', 'compare'].includes(kind) && calibrationForm && calibrationFile) {
      pendingCalibration = new FormData(calibrationForm);
    }
    if (kind === 'compare') {
      const input = document.getElementById('comparison-pages');
      const pages = input.value.trim() ? input.value.split(',').map(value => Number(value.trim())) : [];
      if (pages.length > 10 || pages.some(value => !Number.isInteger(value) || value < 1)) {
        input.setCustomValidity('Use up to 10 positive page numbers, separated by commas.'); input.reportValidity(); return;
      }
      input.setCustomValidity('');
      url = `/api/projects/${projectId}/compare`;
      options = {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({pages})};
    }
    if (pollTimer) window.clearTimeout(pollTimer);
    setBusy(true);
    setStatus('queued');
    const stepSetup = document.getElementById('step-setup');
    const stepProcess = document.getElementById('step-process');
    if (stepSetup && kind === 'process') stepSetup.open = false;
    stepProcess?.classList.remove('hidden');
    showWorkspaceTab('review');
    document.querySelector('.job-footer-row')?.classList.remove('hidden');
    stepProcess?.scrollIntoView({behavior: 'smooth', block: 'start'});
    if (message) message.textContent = pendingSettings ? 'Saving settings…' : 'Starting…';
    try {
      if (pendingSettings) {
        await responseJSON(await fetch(`/projects/${projectId}/settings?ajax=1`, {method: 'POST', body: pendingSettings}));
        setSettingsDirty(false);
      }
      if (pendingCalibration) {
        const calResponse = await fetch(calibrationForm.action, {method: 'POST', body: pendingCalibration});
        if (!calResponse.ok || /[?&]level=error(?:&|$)/.test(calResponse.url || '')) {
          let detail = 'Could not upload white-sheet reference.';
          try {
            const html = await calResponse.text();
            const doc = new DOMParser().parseFromString(html, 'text/html');
            const flash = doc.getElementById('flash-toast');
            if (flash && flash.textContent) detail = flash.textContent.replace('×', '').trim() || detail;
          } catch (_) {}
          throw new Error(detail);
        }
      }
      if (message) message.textContent = 'Starting…';
      const data = await responseJSON(await fetch(url, options));
      activeJob = data.job_id;
      pollJob();
    } catch (error) {
      setBusy(false);
      setStatus('error');
      if (message) message.textContent = error.message;
    }
  }

  async function reduceGlareOnFlagged(projectId) {
    if (busy || changing) return;
    changing = true;
    if (reduceGlareFlaggedBtn) reduceGlareFlaggedBtn.disabled = true;
    try {
      const result = await responseJSON(await fetch(`/api/projects/${projectId}/pages/reduce-glare-flagged`, {method: 'POST'}));
      if (result.updated_count > 0) {
        if (reduceGlareFlaggedBtn) reduceGlareFlaggedBtn.classList.add('hidden');
        showStaleOutput();
        changing = false;
        await startJob('preprocess', projectId, false);
        return;
      }
      if (reduceGlareFlaggedBtn) reduceGlareFlaggedBtn.classList.add('hidden');
    } catch (error) {
      if (message) message.textContent = error.message;
    } finally {
      changing = false;
      if (reduceGlareFlaggedBtn) reduceGlareFlaggedBtn.disabled = false;
    }
  }

  async function approveAllFlagged(projectId) {
    if (busy || changing) return;
    changing = true;
    if (approveAllBtn) approveAllBtn.disabled = true;
    try {
      await responseJSON(await fetch(`/api/projects/${projectId}/pages/approve-all`, {method: 'POST'}));
      cards().forEach(card => {
        if (card.dataset.excluded === 'true') return;
        const meta = card.querySelector('.page-meta');
        const blocked = Boolean(meta?.querySelector('.badge:not(.badge-done)'));
        card.dataset.attention = String(blocked);
        if (blocked) return;
        meta?.querySelectorAll('.flag-warn').forEach(el => el.classList.remove('flag-warn'));
        if (meta && !meta.querySelector('.badge-done')) {
          const badge = document.createElement('span');
          badge.className = 'badge badge-done';
          badge.textContent = 'Approved';
          meta.prepend(badge);
        }
      });
      filterPages();
    } catch (error) {
      if (message) message.textContent = error.message;
    } finally {
      changing = false;
      if (approveAllBtn) approveAllBtn.disabled = false;
    }
  }

  document.addEventListener('click', event => {
    document.querySelectorAll('details.row-menu[open]').forEach(menu => {
      if (!menu.contains(event.target)) menu.open = false;
    });
    const openNew = event.target.closest('[data-open-new-book]');
    if (openNew) {
      const dlg = document.getElementById('new-book-dialog');
      if (dlg?.showModal) {
        dlg.showModal();
        syncModalScrollLock();
        document.getElementById('new-source-dir')?.focus();
      }
      return;
    }
    if (event.target.closest('[data-close-new-book]')) {
      smoothCloseDialog(document.getElementById('new-book-dialog'));
      return;
    }
    const workspaceTab = event.target.closest('[data-workspace-tab]');
    if (workspaceTab) {
      showWorkspaceTab(workspaceTab.dataset.workspaceTab);
      return;
    }
    const inspTab = event.target.closest('[data-inspector-tab]');
    if (inspTab) {
      const target = inspTab.dataset.inspectorTab;
      document.querySelectorAll('[data-inspector-tab]').forEach(t => {
        const active = t.dataset.inspectorTab === target;
        t.classList.toggle('is-active', active);
        t.setAttribute('aria-selected', String(active));
      });
      document.querySelectorAll('[data-inspector-pane]').forEach(p => {
        p.classList.toggle('hidden', p.dataset.inspectorPane !== target);
      });
      return;
    }
    const card = event.target.closest('.page-card');
    if (card) { openCard(card); return; }
    const action = event.target.closest('[data-review-edit]');
    if (action) { editPage(action.dataset.reviewEdit); return; }
    const navigation = event.target.closest('[data-review-nav]');
    if (navigation) { navigate(navigation.dataset.reviewNav); return; }
    if (event.target.closest('[data-close-modal]')) closePreview();
    const reduceGlareFlagged = event.target.closest('[data-reduce-glare-flagged]');
    if (reduceGlareFlagged) { reduceGlareOnFlagged(reduceGlareFlagged.dataset.reduceGlareFlagged); return; }
    const approveAll = event.target.closest('[data-approve-all]');
    if (approveAll) { approveAllFlagged(approveAll.dataset.approveAll); return; }
    const pageFilter = event.target.closest('[data-page-filter]');
    if (pageFilter) { filter = pageFilter.dataset.pageFilter; filterPages(); }
    const job = event.target.closest('[data-job-kind]');
    if (job) startJob(job.dataset.jobKind, job.dataset.projectId, job.dataset.force === 'true');
  });
  document.addEventListener('keydown', event => {
    const openRowMenu = document.querySelector('details.row-menu[open]');
    if (event.key === 'Escape' && openRowMenu) {
      event.preventDefault();
      openRowMenu.open = false;
      openRowMenu.querySelector('summary')?.focus();
      return;
    }
    if (event.key === 'Escape' && modal?.open) { event.preventDefault(); closePreview(); return; }
    if (/INPUT|SELECT|TEXTAREA/.test(event.target.tagName)) return;
    if (!modal?.open && openRowMenu && (event.key === 'ArrowDown' || event.key === 'ArrowUp')) {
      const items = [...openRowMenu.querySelectorAll('.row-menu-item:not(:disabled)')];
      if (items.length) {
        event.preventDefault();
        const cur = items.indexOf(document.activeElement);
        const next = event.key === 'ArrowDown'
          ? (cur === -1 ? 0 : (cur + 1) % items.length)
          : (cur === -1 ? items.length - 1 : (cur - 1 + items.length) % items.length);
        items[next].focus();
        return;
      }
    }
    if (modal?.open) {
      if (event.key.toLowerCase() === 'c' && !event.repeat) { event.preventDefault(); beginCompare(); return; }
      const shortcuts = {ArrowLeft: () => navigate('previous'), ArrowRight: () => navigate('next'), a: () => editPage('approve'), r: () => editPage('rotate'), f: () => navigate('flagged')};
      const action = shortcuts[event.key] || shortcuts[event.key.toLowerCase()];
      if (action) { event.preventDefault(); action(); }
    } else {
      const card = event.target.closest('.page-card');
      if (card && ['Enter', ' '].includes(event.key)) { event.preventDefault(); openCard(card); }
    }
  });
  document.addEventListener('keyup', event => {
    if (modal?.open && event.key.toLowerCase() === 'c') endCompare();
  });
  function beginCompare() {
    if (!currentData || !sourceSelect || compareSavedSource !== null) return;
    const alt = currentData.images.before ? 'before' : currentData.images.camera ? 'camera' : null;
    if (!alt || sourceSelect.value === alt) return;
    compareSavedSource = sourceSelect.value;
    sourceSelect.value = alt;
    compareHoldBtn?.classList.add('compare-active');
    setSource();
  }
  function endCompare() {
    if (compareSavedSource === null || !sourceSelect) return;
    sourceSelect.value = compareSavedSource;
    compareSavedSource = null;
    compareHoldBtn?.classList.remove('compare-active');
    setSource();
  }
  compareHoldBtn?.addEventListener('pointerdown', beginCompare);
  ['pointerup', 'pointerleave', 'pointercancel'].forEach(ev => compareHoldBtn?.addEventListener(ev, endCompare));
  zoomResetBtn?.addEventListener('click', () => { if (zoom) { zoom.value = '100'; applyZoom(); } });
  function closeOtherReviewDetails(except) {
    [cropDetails, splitDetails, quadDetails].forEach(details => {
      if (details && details !== except && details.open) details.open = false;
    });
  }
  function switchPreviewSource(value) {
    if (!sourceSelect || sourceSelect.value === value) return;
    const option = sourceSelect.querySelector(`[value="${value}"]`);
    if (option && !option.disabled) {
      sourceSelect.value = value;
      setSource();
    }
  }
  cropDetails?.addEventListener('toggle', () => {
    if (cropDetails.open && currentData) {
      closeOtherReviewDetails(cropDetails);
      switchPreviewSource('source');
    }
    syncOverlays();
  });
  splitDetails?.addEventListener('toggle', () => {
    if (splitDetails.open && currentData) {
      closeOtherReviewDetails(splitDetails);
      if (currentData.side !== 'single' && currentData.images.camera) switchPreviewSource('camera');
    }
    syncOverlays();
  });
  quadDetails?.addEventListener('toggle', () => {
    if (quadDetails.open && currentData) {
      closeOtherReviewDetails(quadDetails);
      if (currentData.images.camera) switchPreviewSource('camera');
    }
    syncOverlays();
  });
  ['crop-left', 'crop-top', 'crop-right', 'crop-bottom', 'split-position'].forEach(id => {
    document.getElementById(id)?.addEventListener('input', syncOverlays);
  });
  modal?.addEventListener('cancel', event => { event.preventDefault(); closePreview(); });
  sourceSelect?.addEventListener('change', setSource);
  zoom?.addEventListener('input', applyZoom);
  cancel?.addEventListener('click', async () => {
    if (!activeJob) return;
    try { await responseJSON(await fetch(`/api/jobs/${activeJob}/cancel`, {method: 'POST'})); cancel.disabled = true; cancel.textContent = 'Cancellation requested…'; }
    catch (error) { if (message) message.textContent = error.message; }
  });
  document.querySelectorAll('[data-use-engine]').forEach(button => button.addEventListener('click', async () => {
    if (busy) return;
    button.disabled = true;
    try {
      const data = await responseJSON(await fetch(`/api/projects/${button.dataset.projectId}/engine`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({engine: button.dataset.useEngine})}));
      const select = document.querySelector('[name="ocr_engine"]'); if (select) select.value = data.engine;
      showStaleOutput();
      if (message) message.textContent = 'Engine saved. Process book to apply it.';
    } catch (error) { if (message) message.textContent = error.message; }
    finally { button.disabled = false; }
  }));
  window.addEventListener('pagehide', () => { if (pollTimer) window.clearTimeout(pollTimer); if (pageJobTimer) window.clearTimeout(pageJobTimer); if (rotateTimer) window.clearTimeout(rotateTimer); ++viewToken; });
  function nativePickerReady() {
    if (window.pywebview?.api?.choose_directory) {
      document.querySelectorAll('[data-folder-picker]').forEach(button => button.classList.remove('hidden'));
    }
    if (window.pywebview?.api?.open_folder) {
      document.querySelectorAll('[data-open-folder]').forEach(button => button.classList.remove('hidden'));
    }
  }
  window.addEventListener('pywebviewready', nativePickerReady);
  nativePickerReady();
  const FORBIDDEN_FILENAME_RE = /[\\/:*?"<>|#%\x00-\x1f]/g;
  const WINDOWS_RESERVED_RE = /^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$/i;
  function safePdfFilename(raw) {
    let cleaned = String(raw || '').trim()
      .replace(/[\\/:*?"<>|#%\x00-\x1f]+/g, ' ')
      .replace(/\s+/g, ' ')
      .replace(/^[ .]+|[ .]+$/g, '');
    const stem = cleaned.split('.', 1)[0].replace(/[ .]+$/g, '');
    if (!cleaned || WINDOWS_RESERVED_RE.test(cleaned) || WINDOWS_RESERVED_RE.test(stem)) {
      cleaned = 'book';
    }
    cleaned = cleaned.slice(0, 120).replace(/[ .]+$/g, '') || 'book';
    return `${cleaned}.pdf`;
  }
  function titleFilenameWarning(raw) {
    const text = String(raw || '');
    const trimmed = text.trim();
    if (!trimmed) return '';
    const badChars = [];
    for (const match of text.matchAll(FORBIDDEN_FILENAME_RE)) {
      const ch = match[0];
      const label = ch.charCodeAt(0) < 0x20 ? 'control characters' : ch;
      if (!badChars.includes(label)) badChars.push(label);
    }
    const saved = safePdfFilename(text);
    if (badChars.length > 0) {
      return `Can't use ${badChars.join(' ')} in PDF file names — it will be saved as "${saved}".`;
    }
    const stem = trimmed.split('.', 1)[0].replace(/[ .]+$/g, '');
    if (WINDOWS_RESERVED_RE.test(trimmed) || WINDOWS_RESERVED_RE.test(stem)) {
      return `"${trimmed}" is reserved on Windows — it will be saved as "${saved}".`;
    }
    return '';
  }
  document.querySelectorAll('input[name="title"]').forEach((input, idx) => {
    const field = input.closest('.field');
    if (!field) return;
    const msgId = input.id ? `${input.id}-filename-error` : `title-filename-error-${idx}`;
    const msg = document.createElement('span');
    msg.id = msgId;
    msg.className = 'field-error hidden';
    msg.setAttribute('role', 'alert');
    msg.setAttribute('aria-live', 'polite');
    field.appendChild(msg);
    const update = () => {
      const warning = titleFilenameWarning(input.value);
      if (warning) {
        input.classList.add('is-invalid');
        input.setAttribute('aria-invalid', 'true');
        input.setAttribute('aria-describedby', msgId);
        msg.textContent = warning;
        msg.classList.remove('hidden');
      } else {
        input.classList.remove('is-invalid');
        input.removeAttribute('aria-invalid');
        if (input.getAttribute('aria-describedby') === msgId) {
          input.removeAttribute('aria-describedby');
        }
        msg.textContent = '';
        msg.classList.add('hidden');
      }
    };
    input.addEventListener('input', update);
    input.addEventListener('change', update);
    update();
  });
  const newSourceDir = document.getElementById('new-source-dir');
  const newTitle = document.getElementById('new-title');
  if (newSourceDir && newTitle) {
    let manualTitle = Boolean(newTitle.value.trim());
    newTitle.addEventListener('input', () => { manualTitle = Boolean(newTitle.value.trim()); });
    const syncFolderTitle = () => {
      if (manualTitle) return;
      const parts = newSourceDir.value.trim().replace(/[\\/]+$/, '').split(/[\\/]/);
      const leaf = parts[parts.length - 1] || '';
      if (leaf) {
        newTitle.value = leaf;
        newTitle.dispatchEvent(new Event('input', { bubbles: true }));
      }
    };
    newSourceDir.addEventListener('change', syncFolderTitle);
    newSourceDir.addEventListener('input', syncFolderTitle);
  }
  document.querySelectorAll('[data-open-folder]').forEach(button => button.addEventListener('click', () => {
    window.pywebview?.api?.open_folder?.(button.dataset.openFolder);
  }));
  document.querySelectorAll('[data-save-pdf]').forEach(link => link.addEventListener('click', async event => {
    if (!window.pywebview?.api?.save_pdf) return;
    event.preventDefault();
    const feedbackEl = document.getElementById('save-pdf-feedback');
    try {
      const saved = await window.pywebview.api.save_pdf(Number(link.dataset.savePdf));
      if (saved && feedbackEl) {
        feedbackEl.textContent = `Saved to ${saved}`;
        feedbackEl.classList.remove('hidden');
      }
    } catch (error) {
      if (feedbackEl) {
        feedbackEl.textContent = error.message || 'Could not save PDF.';
        feedbackEl.classList.remove('hidden');
      }
    }
  }));
  const flashToast = document.getElementById('flash-toast');
  if (flashToast) {
    if (window.location.search.includes('msg=')) {
      const url = new URL(window.location.href);
      url.searchParams.delete('msg');
      url.searchParams.delete('level');
      window.history.replaceState({}, '', url.pathname + url.search + url.hash);
    }
    const dismissFlash = () => {
      flashToast.classList.add('is-dismissing');
      window.setTimeout(() => flashToast.remove(), 220);
    };
    flashToast.querySelector('[data-close-flash]')?.addEventListener('click', dismissFlash);
    if (flashToast.classList.contains('ok')) window.setTimeout(dismissFlash, 5500);
  }
  const deleteDialog = document.getElementById('confirm-delete-dialog');
  const deleteBody = document.getElementById('delete-dialog-body');
  let pendingDeleteForm = null;
  document.querySelectorAll('dialog').forEach(dialog => dialog.addEventListener('close', syncModalScrollLock));
  document.getElementById('delete-cancel-btn')?.addEventListener('click', () => { pendingDeleteForm = null; smoothCloseDialog(deleteDialog); });
  document.getElementById('delete-confirm-btn')?.addEventListener('click', () => {
    const form = pendingDeleteForm;
    pendingDeleteForm = null;
    smoothCloseDialog(deleteDialog, () => form?.submit());
  });
  document.getElementById('new-book-dialog')?.addEventListener('cancel', event => {
    event.preventDefault();
    smoothCloseDialog(event.currentTarget);
  });
  const clearOutBtn = document.getElementById('clear-output-dir-btn');
  const outDirInput = document.getElementById('default-output-dir');
  const unsavedPill = document.getElementById('settings-unsaved-pill');
  if (outDirInput && unsavedPill) {
    outDirInput.addEventListener('input', () => unsavedPill.classList.remove('hidden'));
    outDirInput.addEventListener('change', () => unsavedPill.classList.remove('hidden'));
  }
  clearOutBtn?.addEventListener('click', () => {
    if (!outDirInput) return;
    outDirInput.value = '';
    outDirInput.dispatchEvent(new Event('change', {bubbles: true}));
    outDirInput.focus();
  });
  document.querySelectorAll('[data-confirm-delete]').forEach(form => form.addEventListener('submit', event => {
    const title = form.dataset.confirmDelete || 'this book';
    if (deleteDialog?.showModal && deleteBody) {
      event.preventDefault();
      pendingDeleteForm = form;
      deleteBody.textContent = `Delete "${title}" and its generated files? Your original camera photos will not be deleted.`;
      deleteDialog.showModal();
      syncModalScrollLock();
    } else if (!window.confirm(`Delete "${title}" and its generated files? Original camera photos will not be deleted.`)) {
      event.preventDefault();
    }
  }));
  document.querySelectorAll('[data-folder-picker]').forEach(button => button.addEventListener('click', async () => {
    if (busy || !window.pywebview?.api?.choose_directory) return;
    button.disabled = true;
    const input = document.getElementById(button.dataset.folderPicker);
    try {
      const directory = await window.pywebview.api.choose_directory(input.value);
      if (directory) { input.value = directory; input.dispatchEvent(new Event('change', {bubbles: true})); input.focus(); }
    } catch (error) {
      input.setCustomValidity('The native folder picker could not open. You can still enter the path manually.');
      input.reportValidity();
      window.setTimeout(() => input.setCustomValidity(''), 3000);
    } finally { button.disabled = busy; }
  }));
  filterPages();
  document.querySelectorAll?.('input[type="range"]')?.forEach?.((el) => {
    syncRangeFill(el);
    el.addEventListener?.('input', () => syncRangeFill(el));
    el.addEventListener?.('change', () => syncRangeFill(el));
  });
  const lightToggle = document.getElementById('level-lighting-toggle');
  const lightRange = document.getElementById('lighting-strength');
  const lightVal = document.getElementById('lighting-strength-value');
  if (lightRange && lightVal) {
    const syncLight = () => {
      lightVal.textContent = `${lightRange.value}%`;
      syncRangeFill(lightRange);
      if (lightToggle) lightRange.disabled = busy || !lightToggle.checked;
    };
    lightRange.addEventListener('input', syncLight);
    lightToggle?.addEventListener('change', syncLight);
    syncLight();
  }
  document.querySelectorAll('[data-fill-compare]').forEach(button => button.addEventListener('click', () => {
    const input = document.getElementById('comparison-pages');
    if (input) { input.value = button.dataset.fillCompare || ''; input.focus(); }
  }));
  const compareTabs = [...document.querySelectorAll('[data-compare-tab]')];
  const comparePanels = [...document.querySelectorAll('[data-compare-panel]')];
  compareTabs.forEach(tab => tab.addEventListener('click', () => {
    const pno = tab.dataset.compareTab;
    compareTabs.forEach(t => {
      const active = t.dataset.compareTab === pno;
      t.classList.toggle('is-active', active);
      t.setAttribute('aria-selected', String(active));
    });
    comparePanels.forEach(panelEl => panelEl.classList.toggle('hidden', panelEl.dataset.comparePanel !== pno));
  }));
  // Keep already-active topbar nav icons/links clickable with crisp scale(0.98)
  // feedback and zero redundant page-reload flash (matching Lore's chrome).
  document.querySelectorAll('a.icon-btn[aria-current="page"], a.pillar-tab[aria-current="page"]').forEach(link => {
    link.setAttribute('draggable', 'false');
    link.addEventListener('click', (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
      try {
        const target = new URL(link.href, window.location.href);
        if (target.pathname === window.location.pathname && !window.location.search) {
          event.preventDefault();
        }
      } catch (_) {}
    });
  });
  if (panel?.dataset.jobId) { activeJob = panel.dataset.jobId; setBusy(true); pollJob(); }
})();
