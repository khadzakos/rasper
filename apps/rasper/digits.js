const art = document.querySelector("#digit-art");
const panel = art.closest("button");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const alphabet = "@#%&*+=?/<>:;0123456789";
const glyphs = [
  ["01110","11011","11011","11011","11011","11011","01110"],
  ["00100","01100","00100","00100","00100","00100","01110"],
  ["01110","11011","00011","00110","01100","11000","11111"],
  ["11110","00011","00011","01110","00011","00011","11110"],
  ["00011","00111","01111","11011","11111","00011","00011"],
  ["11111","11000","11000","11110","00011","11011","01110"],
  ["00110","01100","11000","11110","11011","11011","01110"],
  ["11111","00011","00010","00110","01100","01100","01100"],
  ["01110","11011","11011","01110","11011","11011","01110"],
  ["01110","11011","11011","01111","00011","00110","01100"],
];

const columns = 36;
const rows = 25;
const duration = 920;
let digit = 0;
let picture = [];
let frame = 0;
let timer = 0;

function pointsFor(value) {
  const points = [];
  glyphs[value].forEach((line, row) => {
    [...line].forEach((cell, column) => {
      if (cell === "0") return;
      for (let dy = 0; dy < 3; dy++) {
        for (let dx = 0; dx < 4; dx++) {
          const index = points.length + value * 7;
          points.push({
            x: column * 4 + dx + 8,
            y: row * 3 + dy + 2,
            originX: Math.random() * (columns - 1),
            originY: Math.random() * (rows - 1),
            delay: Math.random() * 0.62,
            symbol: alphabet[(index * 13 + Math.floor(index / 4)) % alphabet.length],
          });
        }
      }
    });
  });
  return points;
}

function render(progress) {
  const grid = Array.from({length: rows}, () => Array(columns).fill(" "));
  for (const point of picture) {
    const fraction = Math.max(0, Math.min(1, (progress - point.delay) / (1 - point.delay)));
    const eased = 1 - (1 - fraction) ** 3;
    const x = Math.round(point.originX + (point.x - point.originX) * eased);
    const y = Math.round(point.originY + (point.y - point.originY) * eased);
    grid[y][x] = fraction === 1 ? point.symbol : alphabet[Math.floor(Math.random() * alphabet.length)];
  }
  art.textContent = grid.map(line => line.join("")).join("\n");
}

function advance() {
  clearTimeout(timer);
  cancelAnimationFrame(frame);
  digit = (digit + 1) % glyphs.length;
  picture = pointsFor(digit);
  if (reducedMotion.matches) {
    render(1);
    return;
  }
  const start = performance.now();
  function draw(now) {
    const progress = Math.min(1, (now - start) / duration);
    render(progress);
    if (progress < 1) frame = requestAnimationFrame(draw);
    else timer = setTimeout(advance, 1700);
  }
  frame = requestAnimationFrame(draw);
}

function resetMotion() {
  clearTimeout(timer);
  cancelAnimationFrame(frame);
  render(1);
  if (!reducedMotion.matches) timer = setTimeout(advance, 1700);
}

picture = pointsFor(digit);
resetMotion();
panel.addEventListener("click", advance);
reducedMotion.addEventListener("change", resetMotion);
