// Small dependency-free SVG line chart in the app's ink-on-paper style.
// One y-axis per chart; series are distinguished by dash pattern plus a legend
// and direct end labels (never colour alone); every chart has a crosshair
// tooltip and a table view.
import {el} from './ui.js';

const NS = 'http://www.w3.org/2000/svg';
const svg = (tag, attrs = {}) => {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  return node;
};
const DASHES = ['', '6 4', '2 3'];

function niceTicks(min, max, count = 4) {
  if (min === max) { const pad = Math.abs(min) * 0.1 || 1; min -= pad; max += pad; }
  const step0 = (max - min) / count, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const lo = Math.floor(min / step) * step, hi = Math.ceil(max / step) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(+v.toFixed(10));
  return {lo, hi, ticks};
}

/**
 * lineChart({title, note, xLabel, series: [{name, points: [[x, y]...]}], format, domain, reference})
 * domain: optional fixed [min, max]; reference: optional y value drawn as a labelled hairline.
 */
export function lineChart({title, note = '', xLabel = 'step', series, format = v => v.toFixed(3), domain, reference}) {
  const figure = el('figure', {class: 'chart'});
  const head = el('figcaption', {class: 'chart-head'}, el('span', {class: 'chart-title'}, title), note ? el('span', {class: 'small muted'}, note) : null);
  figure.append(head);
  const drawn = series.filter(s => s.points.length);
  if (!drawn.length) { figure.append(el('p', {class: 'empty'}, 'No steps logged yet.')); return figure; }
  if (drawn.length > 1) head.append(el('span', {class: 'chart-legend'}, drawn.map((s, i) =>
    el('span', {class: 'legend-item'}, legendSwatch(i), s.name))));

  const W = 520, H = 190, M = {top: 12, right: drawn.length > 1 ? 74 : 16, bottom: 28, left: 52};
  const xs = drawn.flatMap(s => s.points.map(p => p[0])), ys = drawn.flatMap(s => s.points.map(p => p[1]));
  if (reference !== undefined) ys.push(reference);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const {lo, hi, ticks} = niceTicks(domain ? domain[0] : Math.min(...ys), domain ? domain[1] : Math.max(...ys));
  const x = v => M.left + (xMax === xMin ? (W - M.left - M.right) / 2 : (v - xMin) / (xMax - xMin) * (W - M.left - M.right));
  const y = v => M.top + (1 - (v - lo) / (hi - lo)) * (H - M.top - M.bottom);

  const root = svg('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${title} by ${xLabel}`, class: 'chart-svg'});
  for (const t of ticks) {
    root.append(svg('line', {x1: M.left, x2: W - M.right, y1: y(t), y2: y(t), class: 'chart-grid'}));
    const label = svg('text', {x: M.left - 8, y: y(t) + 4, 'text-anchor': 'end', class: 'chart-tick'});
    label.textContent = format(t);
    root.append(label);
  }
  root.append(svg('line', {x1: M.left, x2: W - M.right, y1: H - M.bottom, y2: H - M.bottom, class: 'chart-axis'}));
  const xTicks = [...new Set([xMin, Math.round((xMin + xMax) / 2), xMax])];
  xTicks.forEach((t, i) => {
    const anchor = i === 0 && xTicks.length > 1 ? 'start' : i === xTicks.length - 1 && xTicks.length > 1 ? 'end' : 'middle';
    const label = svg('text', {x: x(t), y: H - M.bottom + 16, 'text-anchor': anchor, class: 'chart-tick'});
    label.textContent = i === 0 ? `${xLabel} ${t}` : String(t);
    root.append(label);
  });
  if (reference !== undefined) {
    root.append(svg('line', {x1: M.left, x2: W - M.right, y1: y(reference), y2: y(reference), class: 'chart-reference'}));
  }
  drawn.forEach((s, i) => {
    const d = s.points.map((p, j) => `${j ? 'L' : 'M'}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join('');
    root.append(svg('path', {d, class: 'chart-line', 'stroke-dasharray': DASHES[i] || undefined}));
    const last = s.points[s.points.length - 1];
    if (drawn.length > 1) {
      const label = svg('text', {x: x(last[0]) + 6, y: y(last[1]) + 4, class: 'chart-label'});
      label.textContent = s.name;
      root.append(label);
    }
  });

  // Crosshair + tooltip: nearest logged step under the pointer.
  const cross = svg('line', {y1: M.top, y2: H - M.bottom, class: 'chart-cross', visibility: 'hidden'});
  const dots = drawn.map(() => svg('circle', {r: 4, class: 'chart-dot', visibility: 'hidden'}));
  root.append(cross, ...dots);
  const tip = el('div', {class: 'chart-tip', hidden: true});
  const hit = svg('rect', {x: M.left, y: M.top, width: W - M.left - M.right, height: H - M.top - M.bottom, class: 'chart-hit'});
  root.append(hit);
  const steps = [...new Set(xs)].sort((a, b) => a - b);
  const move = event => {
    const box = root.getBoundingClientRect();
    const px = (event.clientX - box.left) / box.width * W;
    const step = steps.reduce((best, s) => Math.abs(x(s) - px) < Math.abs(x(best) - px) ? s : best, steps[0]);
    cross.setAttribute('x1', x(step)); cross.setAttribute('x2', x(step)); cross.setAttribute('visibility', 'visible');
    const rows = [];
    drawn.forEach((s, i) => {
      const point = s.points.find(p => p[0] === step);
      if (!point) { dots[i].setAttribute('visibility', 'hidden'); return; }
      dots[i].setAttribute('cx', x(point[0])); dots[i].setAttribute('cy', y(point[1])); dots[i].setAttribute('visibility', 'visible');
      rows.push(el('div', {}, drawn.length > 1 ? `${s.name}: ` : '', el('strong', {}, format(point[1]))));
    });
    tip.replaceChildren(el('div', {class: 'small muted'}, `${xLabel} ${step}`), ...rows);
    tip.hidden = false;
    const left = (x(step) / W) * box.width;
    tip.style.left = `${Math.min(left + 12, box.width - 140)}px`;
  };
  const leave = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); dots.forEach(d => d.setAttribute('visibility', 'hidden')); };
  hit.addEventListener('pointermove', move);
  hit.addEventListener('pointerleave', leave);

  figure.append(el('div', {class: 'chart-plot'}, root, tip));
  const table = el('table', {class: 'table'},
    el('thead', {}, el('tr', {}, el('th', {}, xLabel), drawn.map(s => el('th', {}, s.name)))),
    el('tbody', {}, steps.map(step => el('tr', {}, el('td', {}, String(step)),
      drawn.map(s => { const p = s.points.find(q => q[0] === step); return el('td', {}, p ? format(p[1]) : '—'); })))));
  figure.append(el('details', {class: 'chart-table'}, el('summary', {class: 'small'}, 'Table'), table));
  return figure;
}

function legendSwatch(index) {
  const node = svg('svg', {width: 22, height: 8, 'aria-hidden': 'true'});
  node.append(svg('line', {x1: 1, x2: 21, y1: 4, y2: 4, class: 'chart-line', 'stroke-dasharray': DASHES[index] || undefined}));
  return node;
}
