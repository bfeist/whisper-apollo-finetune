"use strict";

function paintWaveform(canvas, samples, leftFrame, rightFrame, playFrame) {
  const width = Math.round(canvas.clientWidth * devicePixelRatio);
  const height = Math.round(canvas.clientHeight * devicePixelRatio);
  if (!width || !height) return;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  const center = height / 2;
  ctx.fillStyle = "#354355";
  ctx.fillRect(0, center, width, 1);
  if (!samples?.length) return;
  const left = leftFrame * width / samples.length;
  const right = rightFrame * width / samples.length;
  if (leftFrame > 0 || rightFrame < samples.length) {
    ctx.fillStyle = "#233043";
    ctx.fillRect(left, 0, right - left, height);
  }
  const bar = Math.max(2, Math.round(3 * devicePixelRatio));
  for (let x = 0; x < width; x += bar) {
    const first = Math.floor(x * samples.length / width);
    const end = Math.min(samples.length, Math.ceil((x + bar) * samples.length / width));
    let peak = 0;
    for (let i = first; i < end; i++) peak = Math.max(peak, Math.abs(samples[i]));
    const half = Math.max(1, Math.sqrt(peak / 32768) * center * 0.95);
    ctx.fillStyle = (x >= left && x <= right) ? "#ffc477" : "#6f829a";
    ctx.fillRect(x, center - half, bar - 1, half * 2);
  }
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(playFrame * width / samples.length, 0, 2, height);
}
