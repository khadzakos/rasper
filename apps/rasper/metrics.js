const updateMetricCharts = (() => {
  const keys = ["loss", "accuracy"];
  const format = {
    loss: value => value.toLocaleString("ru", { maximumFractionDigits: 3 }),
    accuracy: value => value.toLocaleString("ru", { style: "percent", maximumFractionDigits: 1 }),
  };
  let series = { train: [], eval: [] };
  let signature = "";

  function draw(key) {
    const canvas = document.querySelector(`#${key}-chart`);
    const { width, height } = canvas.getBoundingClientRect();
    if (width === 0 || height === 0) return;

    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    ctx.font = "11px monospace";

    const train = series.train.filter(point => Number.isFinite(point[key]));
    const evaluation = series.eval.filter(point => Number.isFinite(point[key]));
    const points = [...train, ...evaluation];
    const latest = document.querySelector(`#${key}-latest`);
    if (!points.length) {
      ctx.fillStyle = "#5b5d54";
      ctx.textAlign = "center";
      ctx.fillText("Метрики появятся после запуска", width / 2, height / 2);
      latest.textContent = "";
      return;
    }

    const left = 51;
    const right = width - 18;
    const top = 14;
    const bottom = height - 38;
    const lastStep = Math.max(...points.map(point => point.step));
    const values = points.map(point => point[key]);
    const rawMin = Math.min(...values);
    const rawMax = Math.max(...values);
    const margin = Math.max((rawMax - rawMin) * 0.12, key === "accuracy" ? 0.02 : 0.01);
    const min = Math.max(0, rawMin - margin);
    const max = key === "accuracy" ? Math.min(1, rawMax + margin) : rawMax + margin;
    const x = step => left + (right - left) * step / lastStep;
    const y = value => bottom - (bottom - top) * (value - min) / (max - min);

    for (let tick = 0; tick <= 4; tick++) {
      const value = min + (max - min) * tick / 4;
      const yy = y(value);
      ctx.strokeStyle = "#deded6";
      ctx.beginPath();
      ctx.moveTo(left, yy);
      ctx.lineTo(right, yy);
      ctx.stroke();
      ctx.fillStyle = "#5b5d54";
      ctx.textAlign = "right";
      ctx.fillText(format[key](value), left - 6, yy + 3);
    }
    ctx.textAlign = "center";
    for (const step of new Set([0, Math.round(lastStep / 2), lastStep])) {
      ctx.fillText(String(step), x(step), bottom + 15);
    }
    ctx.fillText("Батчи обучения", (left + right) / 2, height - 4);

    function plot(samples, color, dash, markers) {
      if (!samples.length) return;
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = markers ? 2 : 1.4;
      ctx.setLineDash(dash);
      ctx.beginPath();
      samples.forEach((point, index) => {
        if (index === 0) ctx.moveTo(x(point.step), y(point[key]));
        else ctx.lineTo(x(point.step), y(point[key]));
      });
      ctx.stroke();
      ctx.setLineDash([]);
      if (markers || samples.length === 1) {
        for (const point of samples) {
          ctx.beginPath();
          ctx.arc(x(point.step), y(point[key]), 3, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }

    plot(train, "#777a6d", [], false);
    plot(evaluation, "#171815", [5, 4], true);
    latest.textContent = [
      train.length && `Батч ${train.at(-1).step} · ${format[key](train.at(-1)[key])}`,
      evaluation.length && `Тест · ${format[key](evaluation.at(-1)[key])}`,
    ].filter(Boolean).join("  /  ");
  }

  if (document.body.dataset.view !== "graph") {
    const observer = new ResizeObserver(() => keys.forEach(draw));
    keys.forEach(key => observer.observe(document.querySelector(`#${key}-chart`)));
  }

  return metrics => {
    const next = JSON.stringify(metrics);
    if (next === signature) return;
    signature = next;
    series = { train: [], eval: [] };
    for (const point of metrics) series[point.phase]?.push(point);
    keys.forEach(draw);
  };
})();
