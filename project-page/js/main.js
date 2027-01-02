// Interactive diagram tabs + HALE-WAM-style flowing crimson particle stream for Helion.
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

// Interactive 7-impact showcase video tabs inside #results.
const impactTabs = document.querySelectorAll('[data-impact-src]');
const impactVideo = document.getElementById('impact-video');
const impactSource = document.getElementById('impact-video-src');
const impactCap = document.getElementById('impact-video-caption');
const impactBlogLink = document.getElementById('impact-blog-link');
const impactGifLink = document.getElementById('impact-gif-link');

impactTabs.forEach((btn) => {
  btn.addEventListener('click', () => {
    impactTabs.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
    if (impactSource && impactVideo) {
      impactSource.src = btn.dataset.impactSrc;
      impactVideo.setAttribute('aria-label', btn.dataset.impactAlt || '');
      impactVideo.load();
    }
    if (impactCap) impactCap.textContent = btn.dataset.impactCaption || '';
    if (impactBlogLink && btn.dataset.impactBlog) impactBlogLink.href = btn.dataset.impactBlog;
    if (impactGifLink && btn.dataset.impactGif) impactGifLink.href = btn.dataset.impactGif;
  });
});

// HALE-WAM-inspired flowing particle stream: dots, trails on every 3rd, halos on every 12th.
const canvas = document.getElementById('hero-canvas');
const pauseBtn = document.getElementById('pause');
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
if (canvas) {
  const ctx = canvas.getContext('2d');
  const colors = ['#b81d2c', '#701329', '#e2674f', '#4d5873'];
  const count = 84;
  const particles = Array.from({ length: count }, (_, i) => ({
    lane: (i / count - 0.5) * 1.15,
    speed: 0.045 + (i % 7) * 0.008,
    phase: (i * 0.6180339) % 1,
    amp: 0.04 + (i % 5) * 0.015,
    freq: 1.5 + (i % 4) * 0.45,
  }));

  let width = 0;
  let height = 0;
  let paused = reduce;
  let time = 0;

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  resize();
  window.addEventListener('resize', resize);

  const pos = (p, prog) => {
    const x = prog;
    const converge = Math.sin(prog * Math.PI);
    const y = 0.5 + p.lane * (0.62 - 0.34 * converge) + Math.sin(prog * Math.PI * p.freq + p.phase * 6.28) * p.amp;
    return { x: x * width, y: y * height };
  };

  const drawDot = (pt, r, color, alpha) => {
    ctx.globalAlpha = alpha;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
    ctx.fill();
  };

  const drawTrail = (p, prog, color) => {
    ctx.globalAlpha = 0.36;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    for (let k = 0; k <= 8; k += 1) {
      const pt = pos(p, Math.max(0, prog - 0.018 * k));
      if (k === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    }
    ctx.stroke();
  };

  const render = () => {
    ctx.clearRect(0, 0, width, height);
    const narrow = width < 700;
    particles.forEach((p, i) => {
      if (narrow && i % 2 === 1) return;
      const color = colors[i % colors.length];
      const prog = (p.phase + time * p.speed) % 1;
      const head = pos(p, prog);
      const size = (1.1 + 1.5 * prog) * (narrow ? 0.7 : 1);
      if (i % 3 === 0) drawTrail(p, prog, color);
      if (i % 12 === 0) drawDot(head, size * 3, color, 0.16);
      drawDot(head, size, color, 0.55 + 0.4 * prog);
    });
    ctx.globalAlpha = 1;
  };

  if (pauseBtn) {
    const syncBtn = () => {
      pauseBtn.textContent = paused ? 'Play' : 'Pause';
      pauseBtn.setAttribute('aria-pressed', String(paused));
    };
    syncBtn();
    pauseBtn.addEventListener('click', () => {
      paused = !paused;
      syncBtn();
    });
  }

  const loop = () => {
    if (!paused) time += 0.016;
    render();
    requestAnimationFrame(loop);
  };
  render();
  if (!reduce) requestAnimationFrame(loop);
}
