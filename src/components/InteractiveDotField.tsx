import { useEffect, useRef } from 'react';

interface Dot {
  ox: number;
  oy: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
}

const SPACING = 24;
const REPEL_RADIUS = 135;
const REPEL_FORCE = 7.5;
const SPRING_K = 0.085;
const DAMPING = 0.78;

/**
 * Interactive darkroom dot grid that gently parts away from the cursor with spring physics,
 * pausing its animation loop automatically once dots settle back at rest.
 */
export function InteractiveDotField() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reduceMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let dots: Dot[] = [];
    let pointerX = -9999;
    let pointerY = -9999;
    let rafId: number | null = null;

    const buildGrid = () => {
      const rect = parent.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      width = Math.max(1, Math.round(rect.width));
      height = Math.max(1, Math.round(rect.height));
      dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;

      dots = [];
      const cols = Math.ceil(width / SPACING) + 1;
      const rows = Math.ceil(height / SPACING) + 1;
      const offsetX = (width - (cols - 1) * SPACING) / 2;
      const offsetY = (height - (rows - 1) * SPACING) / 2;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const ox = offsetX + c * SPACING;
          const oy = offsetY + r * SPACING;
          dots.push({ ox, oy, x: ox, y: oy, vx: 0, vy: 0 });
        }
      }
    };

    const drawFrame = (): boolean => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      let moving = false;
      const rSq = REPEL_RADIUS * REPEL_RADIUS;

      for (let i = 0; i < dots.length; i++) {
        const d = dots[i];
        let influence = 0;

        if (!reduceMotion && pointerX > -9000) {
          const dx = d.x - pointerX;
          const dy = d.y - pointerY;
          const distSq = dx * dx + dy * dy;
          if (distSq < rSq && distSq > 0.01) {
            const dist = Math.sqrt(distSq);
            const falloff = 1 - dist / REPEL_RADIUS;
            const push = falloff * falloff * REPEL_FORCE;
            d.vx += (dx / dist) * push;
            d.vy += (dy / dist) * push;
            influence = falloff;
          }
        }

        // Spring back to origin
        d.vx += (d.ox - d.x) * SPRING_K;
        d.vy += (d.oy - d.y) * SPRING_K;
        d.vx *= DAMPING;
        d.vy *= DAMPING;
        d.x += d.vx;
        d.y += d.vy;

        const disp = Math.hypot(d.x - d.ox, d.y - d.oy);
        if (Math.abs(d.vx) > 0.02 || Math.abs(d.vy) > 0.02 || disp > 0.08) {
          moving = true;
        } else {
          d.x = d.ox;
          d.y = d.oy;
          d.vx = 0;
          d.vy = 0;
        }

        const glow = Math.min(1, Math.max(influence, disp / 18));
        const radius = 1.05 + glow * 1.15;

        if (glow > 0.06) {
          const red = Math.round(215 + 2 * glow);
          const grn = Math.round(212 - 93 * glow);
          const blu = Math.round(204 - 117 * glow);
          const alpha = 0.11 + glow * 0.62;
          ctx.fillStyle = `rgba(${red}, ${grn}, ${blu}, ${alpha.toFixed(3)})`;
        } else {
          ctx.fillStyle = 'rgba(236, 234, 228, 0.09)';
        }

        ctx.beginPath();
        ctx.arc(d.x, d.y, radius, 0, Math.PI * 2);
        ctx.fill();
      }

      return moving;
    };

    const schedule = () => {
      if (rafId != null) return;
      const tick = () => {
        const stillMoving = drawFrame();
        if (stillMoving && !reduceMotion) {
          rafId = requestAnimationFrame(tick);
        } else {
          rafId = null;
        }
      };
      rafId = requestAnimationFrame(tick);
    };

    buildGrid();
    drawFrame();

    const onPointerMove = (e: PointerEvent) => {
      const rect = parent.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (x >= -REPEL_RADIUS && x <= width + REPEL_RADIUS && y >= -REPEL_RADIUS && y <= height + REPEL_RADIUS) {
        pointerX = x;
        pointerY = y;
      } else {
        pointerX = -9999;
        pointerY = -9999;
      }
      if (!reduceMotion) schedule();
    };

    const onPointerLeave = () => {
      pointerX = -9999;
      pointerY = -9999;
      if (!reduceMotion) schedule();
    };

    const ro = new ResizeObserver(() => {
      buildGrid();
      drawFrame();
    });
    ro.observe(parent);

    window.addEventListener('pointermove', onPointerMove);
    parent.addEventListener('pointerleave', onPointerLeave);

    return () => {
      if (rafId != null) cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener('pointermove', onPointerMove);
      parent.removeEventListener('pointerleave', onPointerLeave);
    };
  }, []);

  return <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none" />;
}
