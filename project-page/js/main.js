// Interactive diagram tabs + subtle looping hero orbital canvas for Helion.
const tabs = document.querySelectorAll('[data-arch-src]');
const img = document.getElementById('arch-demo-img');
const link = document.getElementById('arch-demo-link');
const cap = document.getElementById('arch-demo-caption');

tabs.forEach((btn) => {
  btn.addEventListener('click', () => {
    tabs.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
    if (img) {
      img.src = btn.dataset.archSrc;
      img.alt = btn.dataset.archAlt || '';
    }
    if (link) link.href = btn.dataset.archSrc;
    if (cap) cap.textContent = btn.dataset.archCaption || '';
  });
});

// Subtle orbital loop animation representing elastic depth (k = 1..4).
const canvas = document.getElementById('hero-canvas');
const pauseBtn = document.getElementById('pause');
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
if (canvas && !reduce) {
  const ctx = canvas.getContext('2d');
  let paused = false;
  let t = 0;

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  resize();
  window.addEventListener('resize', resize);

  if (pauseBtn) {
    pauseBtn.addEventListener('click', () => {
      paused = !paused;
      pauseBtn.setAttribute('aria-pressed', String(paused));
      pauseBtn.textContent = paused ? 'Play' : 'Pause';
    });
  }

  const draw = () => {
    if (!paused) {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);
      const cx = w * 0.5;
      const cy = h * 0.44;
      for (let i = 0; i < 4; i++) {
        const r = Math.min(w, h) * (0.20 + i * 0.085);
        ctx.beginPath();
        ctx.ellipse(cx, cy, r * 1.45, r * 0.72, 0.08 * Math.sin(t * 0.4 + i), 0, Math.PI * 2);
        ctx.strokeStyle = i % 2 === 0 ? 'rgba(217, 119, 6, 0.14)' : 'rgba(15, 118, 110, 0.11)';
        ctx.lineWidth = 1.4;
        ctx.stroke();

        const angle = t * (0.28 - i * 0.04) + i * 1.6;
        const px = cx + Math.cos(angle) * r * 1.45;
        const py = cy + Math.sin(angle) * r * 0.72;
        ctx.beginPath();
        ctx.arc(px, py, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = i % 2 === 0 ? 'rgba(217, 119, 6, 0.48)' : 'rgba(15, 118, 110, 0.42)';
        ctx.fill();
      }
      t += 0.016;
    }
    requestAnimationFrame(draw);
  };
  requestAnimationFrame(draw);
}
