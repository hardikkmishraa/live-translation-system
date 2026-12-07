/**
 * VoiceAffect Interactive Circular Dot Field
 * Concentric circular arrangement with gentle ambient motion,
 * smooth magnetic cursor displacement, size expansion, and soft glow-up.
 */

export function initDotGridBackground(canvasId = 'dotGridCanvas') {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return () => {};

  const ctx = canvas.getContext('2d');
  if (!ctx) return () => {};

  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  const coarsePointerQuery = window.matchMedia('(pointer: coarse)');

  const CONFIG = {
    ringSpacing: 26,
    dotSpacing: 26,
    baseRadius: 1.35,
    maxRadius: 4.8,
    influenceRadius: 185,
    pushStrength: 18,
    cursorLerp: 0.2,
    dotLerp: 0.13,
    ambientDrift: 2.4,
  };

  let width = 0;
  let height = 0;
  let dpr = 1;
  let dots = [];
  let rafId = null;

  const pointer = {
    active: false,
    targetX: -9999,
    targetY: -9999,
    x: -9999,
    y: -9999,
  };

  let palette = readThemePalette();

  function readThemePalette() {
    const isDark = document.documentElement.dataset.theme === 'dark';
    const styles = getComputedStyle(document.documentElement);
    const emoHex = (styles.getPropertyValue('--emo') || '#5b7cff').trim();
    return {
      isDark,
      baseColor: isDark ? 'rgba(236, 235, 245, 0.15)' : 'rgba(28, 27, 46, 0.15)',
      activeColor: emoHex,
    };
  }

  function buildCircularField() {
    dots = [];
    const cx = width / 2;
    const cy = height / 2;
    const maxDist = Math.hypot(cx, cy) + CONFIG.ringSpacing;

    // Center dot
    dots.push({
      homeX: cx,
      homeY: cy,
      x: cx,
      y: cy,
      r: CONFIG.baseRadius,
      glow: 0,
      phase: 0,
      speed: 0.0008,
    });

    let ringIndex = 1;
    for (let radius = CONFIG.ringSpacing; radius <= maxDist; radius += CONFIG.ringSpacing) {
      const circumference = 2 * Math.PI * radius;
      const count = Math.max(6, Math.round(circumference / CONFIG.dotSpacing));
      const angleOffset = (ringIndex % 2) * (Math.PI / count);

      for (let i = 0; i < count; i++) {
        const angle = (i / count) * Math.PI * 2 + angleOffset;
        const hx = cx + Math.cos(angle) * radius;
        const hy = cy + Math.sin(angle) * radius;

        // Keep only dots within or just outside viewport bounds
        if (hx < -CONFIG.ringSpacing || hx > width + CONFIG.ringSpacing ||
            hy < -CONFIG.ringSpacing || hy > height + CONFIG.ringSpacing) {
          continue;
        }

        dots.push({
          homeX: hx,
          homeY: hy,
          x: hx,
          y: hy,
          r: CONFIG.baseRadius,
          glow: 0,
          phase: angle * 2 + ringIndex * 0.45,
          speed: 0.0007 + (ringIndex % 5) * 0.00014,
        });
      }
      ringIndex++;
    }
  }

  function resize() {
    width = window.innerWidth;
    height = window.innerHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(width * dpr));
    canvas.height = Math.max(1, Math.floor(height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    buildCircularField();
    renderStaticOrStart();
  }

  function drawFrame(now = performance.now()) {
    ctx.clearRect(0, 0, width, height);

    const motionEnabled = !reducedMotionQuery.matches;
    const cursorInteractive = motionEnabled && !coarsePointerQuery.matches;

    if (cursorInteractive && pointer.active) {
      pointer.x += (pointer.targetX - pointer.x) * CONFIG.cursorLerp;
      pointer.y += (pointer.targetY - pointer.y) * CONFIG.cursorLerp;
    }

    const rInf = CONFIG.influenceRadius;
    const rInfSq = rInf * rInf;
    const baseR = CONFIG.baseRadius;
    const deltaR = CONFIG.maxRadius - baseR;

    for (let i = 0; i < dots.length; i++) {
      const dot = dots[i];

      // Gentle ambient circular drift
      let targetX = dot.homeX;
      let targetY = dot.homeY;
      if (motionEnabled) {
        const t = now * dot.speed + dot.phase;
        targetX += Math.cos(t) * CONFIG.ambientDrift;
        targetY += Math.sin(t * 0.9) * CONFIG.ambientDrift;
      }

      let targetR = baseR;
      let targetGlow = 0;

      if (cursorInteractive && pointer.active) {
        const dx = targetX - pointer.x;
        const dy = targetY - pointer.y;
        const distSq = dx * dx + dy * dy;

        if (distSq < rInfSq && distSq > 0.001) {
          const dist = Math.sqrt(distSq);
          const norm = 1 - dist / rInf;
          const ease = norm * norm * (3 - 2 * norm);

          // Magnetic ripple push + size expansion + glow
          const push = Math.sin(norm * Math.PI) * CONFIG.pushStrength;
          targetX += (dx / dist) * push;
          targetY += (dy / dist) * push;
          targetR = baseR + deltaR * ease;
          targetGlow = ease;
        }
      }

      if (motionEnabled) {
        dot.x += (targetX - dot.x) * CONFIG.dotLerp;
        dot.y += (targetY - dot.y) * CONFIG.dotLerp;
        dot.r += (targetR - dot.r) * CONFIG.dotLerp;
        dot.glow += (targetGlow - dot.glow) * CONFIG.dotLerp;
      } else {
        dot.x = dot.homeX;
        dot.y = dot.homeY;
        dot.r = baseR;
        dot.glow = 0;
      }

      // Soft outer glow halo for cursor-activated dots
      if (dot.glow > 0.04) {
        ctx.beginPath();
        ctx.arc(dot.x, dot.y, dot.r * 2.7, 0, Math.PI * 2);
        ctx.fillStyle = palette.activeColor;
        ctx.globalAlpha = dot.glow * (palette.isDark ? 0.24 : 0.18);
        ctx.fill();
      }

      // Core dot
      ctx.beginPath();
      ctx.arc(dot.x, dot.y, dot.r, 0, Math.PI * 2);
      if (dot.glow > 0.03) {
        ctx.fillStyle = palette.activeColor;
        ctx.globalAlpha = 0.2 + dot.glow * 0.55;
      } else {
        ctx.fillStyle = palette.baseColor;
        ctx.globalAlpha = 1;
      }
      ctx.fill();
    }

    ctx.globalAlpha = 1;

    if (motionEnabled) {
      rafId = requestAnimationFrame(drawFrame);
    } else {
      rafId = null;
    }
  }

  function startLoop() {
    if (rafId === null) {
      rafId = requestAnimationFrame(drawFrame);
    }
  }

  function renderStaticOrStart() {
    if (reducedMotionQuery.matches) {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      drawFrame(performance.now());
    } else {
      startLoop();
    }
  }

  function onPointerMove(e) {
    if (reducedMotionQuery.matches || coarsePointerQuery.matches) return;
    if (!pointer.active) {
      pointer.x = e.clientX;
      pointer.y = e.clientY;
    }
    pointer.targetX = e.clientX;
    pointer.targetY = e.clientY;
    pointer.active = true;
  }

  function onPointerLeave() {
    pointer.active = false;
  }

  const themeObserver = new MutationObserver(() => {
    palette = readThemePalette();
    if (reducedMotionQuery.matches) {
      drawFrame(performance.now());
    }
  });
  themeObserver.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-theme', 'style'],
  });

  window.addEventListener('resize', resize, { passive: true });
  window.addEventListener('pointermove', onPointerMove, { passive: true });
  document.addEventListener('pointerleave', onPointerLeave, { passive: true });
  window.addEventListener('blur', onPointerLeave, { passive: true });
  reducedMotionQuery.addEventListener?.('change', renderStaticOrStart);

  resize();

  return function destroy() {
    if (rafId !== null) cancelAnimationFrame(rafId);
    themeObserver.disconnect();
    window.removeEventListener('resize', resize);
    window.removeEventListener('pointermove', onPointerMove);
    document.removeEventListener('pointerleave', onPointerLeave);
    window.removeEventListener('blur', onPointerLeave);
    reducedMotionQuery.removeEventListener?.('change', renderStaticOrStart);
  };
}
