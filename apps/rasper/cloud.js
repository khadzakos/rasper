const canvas = document.querySelector(".project-cloud");
const hero = canvas.parentElement;
const context = canvas.getContext("2d");

if (context) {
  const lessMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const pointer = { x: 0, y: 0, active: false };
  let width = 0;
  let height = 0;
  let points = [];
  let frame = 0;
  let lastPaint = null;

  function layout() {
    ({ width, height } = canvas.getBoundingClientRect());
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    points = [];

    const step = clamp(width / 105, 8, 12);
    for (let y = step, row = 0; y < height; y += step, row++) {
      for (let x = step + (row % 2) * step / 2; x < width; x += step) {
        const u = (x - width * 0.72) / (width * 0.61);
        const v = (y - height * (0.50 + 0.09 * Math.sin(u * 3))) / (height * 0.51);
        const edge = 1 - u * u - v * v + 0.06 * Math.sin(x * 0.074 + y * 0.039);
        if (edge <= 0) continue;
        const fade = clamp(edge * 2.4, 0, 1);
        const right = clamp((x / width - 0.38) / 0.62, 0, 1);
        points.push({ x, y, fade, opacity: fade * (0.09 + 0.38 * right), offsetX: 0, offsetY: 0 });
      }
    }
    schedule();
  }

  function paint(now) {
    frame = 0;
    context.clearRect(0, 0, width, height);
    const time = lessMotion.matches ? 0 : now * 0.001;
    const elapsed = lastPaint === null ? 16 : Math.min(now - lastPaint, 50);
    lastPaint = now;
    const ease = lessMotion.matches ? 1 : 1 - Math.exp(-elapsed / (pointer.active ? 85 : 170));
    const reach = clamp(width * 0.055, 32, 64);
    const reachSquared = reach * reach;
    context.fillStyle = "#252820";
    for (const point of points) {
      const phase = point.x * 0.024 + point.y * 0.019;
      const x = point.x + 5 * Math.sin(phase * 0.61 - time * 1.15);
      const y = point.y + 13 * Math.sin(phase - time * 1.8) * point.fade;
      const dx = x - pointer.x;
      const dy = y - pointer.y;
      const force = pointer.active ? 1.3 * Math.exp(-(dx * dx + dy * dy) / reachSquared) : 0;
      point.offsetX += (dx * force - point.offsetX) * ease;
      point.offsetY += (dy * force - point.offsetY) * ease;

      context.globalAlpha = point.opacity;
      context.beginPath();
      context.arc(x + point.offsetX, y + point.offsetY, 0.72 + point.fade * 0.53, 0, Math.PI * 2);
      context.fill();
    }

    context.globalAlpha = 1;
    if (!lessMotion.matches) schedule();
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(paint);
  }

  hero.addEventListener("pointermove", event => {
    const bounds = canvas.getBoundingClientRect();
    pointer.x = event.clientX - bounds.left;
    pointer.y = event.clientY - bounds.top;
    pointer.active = true;
    schedule();
  }, { passive: true });

  function clearPointer() {
    pointer.active = false;
    schedule();
  }

  hero.addEventListener("pointerleave", clearPointer);
  hero.addEventListener("pointercancel", clearPointer);
  lessMotion.addEventListener("change", schedule);
  new ResizeObserver(layout).observe(canvas);
}
