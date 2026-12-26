"use strict";
/* Draws one drill run. All text goes in through textContent, never as markup. */

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const LEVEL_COLOURS = ["--normal", "--advisory", "--watch", "--warning"].map(css);
const pct = (p) => (p === null ? "no data" : p < 0.005 ? "0%" : p > 0.995 ? ">99%" : `${Math.round(p * 100)}%`);
/* Without weather the fire spreads with an assumed wind. Every value that rests on it says so. */
const assumed = (state) => (state.wildfire.wind_note ? "cautious assumption" : "");
const firePct = (p, state) => pct(p) + (p !== null && assumed(state) ? ` (${assumed(state)})` : "");

function svg(tag, attrs = {}, parent, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}

function el(tag, text, parent, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  if (parent) parent.append(node);
  return node;
}

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

/* --- alert levels: shape and letter carry the level, colour only repeats it --- */
const SHAPES = [
  "M8 1a7 7 0 1 0 0 14a7 7 0 1 0 0-14Z",
  "M8 0L16 8L8 16L0 8Z",
  "M8 0.5L16 15H0Z",
  "M4.7 0H11.3L16 4.7V11.3L11.3 16H4.7L0 11.3V4.7Z",
];
function levelIcon(level, parent) {
  const g = svg("g", {}, parent);
  svg("path", { d: SHAPES[level], fill: LEVEL_COLOURS[level], stroke: "#fff", "stroke-width": 1 }, g);
  svg("text", { x: 8, y: level === 2 ? 13 : 11.6, "text-anchor": "middle", "font-size": 9,
    "font-weight": 700, fill: "#191919" }, g, String(level));
  return g;
}
function badge(level, name, parent) {
  const span = el("span", undefined, parent, "badge");
  levelIcon(level, svg("svg", { viewBox: "-1 -1 18 18", "aria-hidden": "true" }, span));
  span.append(name);
  return span;
}

/* --- tooltip --- */
function tip(node, text) {
  const box = $("tip");
  const show = (x, y) => {
    box.textContent = text;
    box.hidden = false;
    box.style.left = `${Math.min(x + 14, innerWidth - box.offsetWidth - 8)}px`;
    box.style.top = `${Math.min(y + 14, innerHeight - box.offsetHeight - 8)}px`;
  };
  node.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
  node.addEventListener("pointerleave", () => { box.hidden = true; });
  node.addEventListener("focus", () => { const r = node.getBoundingClientRect(); show(r.right, r.bottom); });
  node.addEventListener("blur", () => { box.hidden = true; });
}

/* --- map --- */
const VIEW = { x0: -18, y1: 66, scale: 10 }; // km shown left and top; SVG units per km
const LABEL_AT = { T1: [0, -34, "middle"], T3: [-18, -3, "end"], T4: [0, -34, "middle"], T5: [18, 6, "start"], T6: [0, 30, "middle"], T8: [-18, -3, "end"] };
let project;

function setProjection(region) {
  const [west, south, east, north] = region.bounds;
  project = ([lon, lat]) => {
    const x = (lon - west) / (east - west) * region.size_km;
    const y = (lat - south) / (north - south) * region.size_km;
    return [(x - VIEW.x0) * VIEW.scale, (VIEW.y1 - y) * VIEW.scale];
  };
}

const pathOf = (points, close) =>
  points.map((p, i) => (i ? "L" : "M") + project(p).map((v) => v.toFixed(1)).join(" ")).join("") + (close ? "Z" : "");
const cellsPath = (feature) =>
  feature.geometry.coordinates.map((polygon) => pathOf(polygon[0], true)).join("");

function pattern(defs, id, draw, size = 7) {
  const p = svg("pattern", { id, width: size, height: size, patternUnits: "userSpaceOnUse" }, defs);
  draw(p);
}

function drawTerrain(region, parent) {
  const z = region.elevation, n = z.length;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = n;
  const ctx = canvas.getContext("2d"), image = ctx.createImageData(n, n);
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const dx = z[r][Math.min(c + 1, n - 1)] - z[r][Math.max(c - 1, 0)];
    const dy = z[Math.min(r + 1, n - 1)][c] - z[Math.max(r - 1, 0)][c];
    const shade = Math.max(-14, Math.min(9, (dx - dy) * 0.12));
    const base = 238 - z[r][c] * 0.045 + shade, i = ((n - 1 - r) * n + c) * 4;
    image.data.set([base, base + 1, base - 7, 255], i);
  }
  ctx.putImageData(image, 0, 0);
  const [x, y] = project([region.bounds[0], region.bounds[3]]);
  svg("image", { href: canvas.toDataURL(), x, y, width: 640, height: 640, preserveAspectRatio: "none" }, parent);
}

const HAZARD_FILL = {
  floodLikely: { fill: "var(--flood)", "fill-opacity": 0.72 }, floodPossible: { fill: "url(#p-flood)" },
  fireLikely: { fill: "var(--fire)", "fill-opacity": 0.85 }, firePossible: { fill: "url(#p-fire)" },
  seen: { fill: "url(#p-seen)" },
};

function patterns(parent) {
  const defs = svg("defs", {}, parent);
  pattern(defs, "p-flood", (p) => {
    svg("rect", { width: 7, height: 7, fill: "var(--flood)", "fill-opacity": 0.14 }, p);
    svg("path", { d: "M-1 8L8 -1M-1 1L1 -1M6 8L8 6", stroke: "var(--flood)", "stroke-width": 1.5 }, p);
  });
  pattern(defs, "p-fire", (p) => {
    svg("rect", { width: 7, height: 7, fill: "var(--fire)", "fill-opacity": 0.2 }, p);
    svg("circle", { cx: 3.5, cy: 3.5, r: 1.6, fill: "var(--fire-deep)" }, p);
  });
  pattern(defs, "p-seen", (p) =>
    svg("path", { d: "M0 0L7 7M0 7L7 0", stroke: "#191919", "stroke-width": 0.9 }, p));
  const arrow = svg("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 7, refY: 5,
    markerWidth: 4, markerHeight: 4, orient: "auto" }, defs);
  svg("path", { d: "M0 0L10 5L0 10Z", fill: "#191919" }, arrow);
}

function star(cx, cy, r) {
  let d = "";
  for (let i = 0; i < 10; i++) {
    const a = Math.PI * i / 5 - Math.PI / 2, k = i % 2 ? r * 0.45 : r;
    d += `${i ? "L" : "M"}${(cx + k * Math.cos(a)).toFixed(1)} ${(cy + k * Math.sin(a)).toFixed(1)}`;
  }
  return d + "Z";
}

const STATION_SHAPE = {
  river: "M-6 -6h12v12h-12Z", rain: "M0 -7L6 3A6 6 0 1 1 -6 3Z",
  weather: "M-5 0a5 5 0 1 0 10 0a5 5 0 1 0 -10 0Z", seismic: "M-7 -6H7L0 7Z",
};
function stationMark(kind, x, y, parent) {
  return svg("path", { d: STATION_SHAPE[kind], transform: `translate(${x.toFixed(1)} ${y.toFixed(1)})`,
    fill: kind === "seismic" ? "var(--quake)" : kind === "weather" ? "#fff" : "var(--flood-deep)",
    stroke: kind === "weather" ? "#191919" : "#fff", "stroke-width": 1.5 }, parent);
}
function shelterMark(x, y, parent) {
  svg("rect", { x: x - 10, y: y - 10, width: 20, height: 20, rx: 3, fill: "#191919", stroke: "#fff", "stroke-width": 2 }, parent);
  svg("path", { d: `M${x - 6} ${y + 5}V${y - 1}L${x} ${y - 6}L${x + 6} ${y - 1}V${y + 5}Z`, fill: "#fff" }, parent);
}

function label(parent, x, y, text, attrs = {}) {
  return svg("text", { x, y, "font-size": 14, "font-weight": 600, stroke: "#fff", "stroke-width": 4,
    "stroke-linejoin": "round", "paint-order": "stroke", ...attrs }, parent, text);
}

function drawMap(region, state, layers) {
  const map = $("map"), groups = {};
  patterns(map);
  svg("rect", { width: 840, height: 680, fill: "#fafaf8" }, map);
  drawTerrain(region, map);
  const [fx, fy] = project([region.bounds[0], region.bounds[3]]);
  svg("rect", { x: fx, y: fy, width: 640, height: 640, fill: "none", stroke: "#b9bdb5" }, map);
  svg("text", { x: 10, y: 672, "font-size": 12, fill: "#5c5c5c" }, map, "Left margin: outside the mapped basin");
  const group = (name) => (groups[name] = svg("g", {}, map));

  const flood = group("flood");
  for (const f of layers.flood_forecast)
    svg("path", { d: cellsPath(f), ...HAZARD_FILL[f.properties.kind === "likely" ? "floodLikely" : "floodPossible"] }, flood);
  svg("path", { d: pathOf(layers.river[0].geometry.coordinates), fill: "none", stroke: "#0e3d7e",
    "stroke-width": 8, "stroke-linecap": "round" }, map);
  const fire = group("fire");
  for (const f of layers.fire_spread)
    svg("path", { d: cellsPath(f), ...HAZARD_FILL[f.properties.min_probability >= 0.5 ? "fireLikely" : "firePossible"] }, fire);
  const seen = group("satellite");
  for (const f of [...layers.flood_observed, ...layers.burned_observed])
    svg("path", { d: cellsPath(f), ...HAZARD_FILL.seen }, seen);

  const roads = group("roads");
  for (const f of layers.roads) {
    const p = f.properties, d = pathOf(f.geometry.coordinates), shut = p.blocked && !p.usable_before_impact;
    svg("path", { d, stroke: "#fff", "stroke-width": 5, fill: "none", "stroke-opacity": 0.8 }, roads);
    svg("path", { d, stroke: shut ? "#191919" : "var(--road)", "stroke-width": 2, fill: "none",
      ...(shut ? { "stroke-dasharray": "3 5" } : {}) }, roads);
    if (shut) {
      const [a, b] = f.geometry.coordinates.map(project), x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2;
      svg("circle", { cx: x, cy: y, r: 8, fill: "#fff", stroke: "#191919", "stroke-width": 1.5 }, roads);
      svg("path", { d: `M${x - 4} ${y - 4}l8 8m0 -8l-8 8`, stroke: "#191919", "stroke-width": 2 }, roads);
    }
    const hit = svg("path", { d, stroke: "transparent", "stroke-width": 14, fill: "none" }, roads);
    tip(hit, `${p.from} to ${p.to}${p.bridge ? " (bridge)" : ""}\n${shut ? `Closed: ${p.blocked}` : p.blocked ? `Usable only before the ${p.blocked} arrives` : "Open"}`);
  }

  const routes = group("routes"), at = (id) => project([region.nodes[id].lon, region.nodes[id].lat]);
  for (const r of state.routes.filter((r) => r.shelter)) {
    const d = r.path.map((id, i) => (i ? "L" : "M") + at(id).map((v) => v.toFixed(1)).join(" ")).join("");
    svg("path", { d, stroke: "#fff", "stroke-width": 10, fill: "none", "stroke-linejoin": "round" }, routes);
    svg("path", { d, stroke: "#191919", "stroke-width": 5, fill: "none", "stroke-linejoin": "round" }, routes);
    svg("path", { d, stroke: "#ffe27a", "stroke-width": 1.8, fill: "none", "stroke-dasharray": "9 7" }, routes);
  }

  const stations = group("stations");
  for (const s of region.stations) {
    const [x, y] = project([s.lon, s.lat]);
    const node = stationMark(s.kind, x, y, stations);
    tip(node, `${s.id}\n${s.kind} station: ${s.variables.join(", ")}`);
  }

  const quake = group("quake");
  const q = state.earthquake;
  for (const c of layers.catalogue) {
    const [x, y] = project(c.geometry.coordinates);
    if (x < 0 || y < 0 || x > 840 || y > 680) continue;
    tip(svg("circle", { cx: x, cy: y, r: 2 + Math.max(0, c.properties.magnitude), fill: "none",
      stroke: "var(--quake)", "stroke-width": 1.5 }, quake), `Catalogue M${c.properties.magnitude}\n${c.properties.time}`);
  }
  if (q && layers.epicentre.length) {
    const [x, y] = project(layers.epicentre[0].geometry.coordinates);
    if (q.blind_radius_km > 0) {
      svg("circle", { cx: x, cy: y, r: q.blind_radius_km * VIEW.scale, fill: "none", stroke: "var(--quake)",
        "stroke-width": 2, "stroke-dasharray": "8 6" }, quake);
      ["No warning possible", "inside this ring"].forEach((line, i) =>
        label(quake, x, y + 64 + i * 16, line, { "text-anchor": "middle", "font-size": 13, "font-weight": 500 }));
    }
    tip(svg("path", { d: star(x, y, 15), fill: "var(--quake)", stroke: "#fff", "stroke-width": 2 }, quake),
      `Estimated epicentre\nM${q.magnitude.toFixed(1)}, ${q.stations} stations`);
    label(quake, x, y + 32, `M${q.magnitude.toFixed(1)}`, { "text-anchor": "middle" });
  }

  const places = svg("g", {}, map);
  for (const s of region.shelters) {
    const [x, y] = project([s.lon, s.lat]);
    const g = svg("g", { tabindex: 0, "aria-label": `${s.name}, capacity ${s.capacity}` }, places);
    shelterMark(x, y, g);
    label(g, x, y + 27, s.name.replace(" shelter", ""), { "text-anchor": "middle", "font-size": 13, "font-weight": 500 });
    tip(g, `${s.name}\nCapacity ${s.capacity.toLocaleString("en")}`);
  }
  const risk = Object.fromEntries(state.towns.map((t) => [t.town, t]));
  for (const t of region.towns) {
    const [x, y] = project([t.lon, t.lat]), r = risk[t.id];
    const g = svg("g", { tabindex: 0, "aria-label": `${t.name}: ${r.level_name}` }, places);
    levelIcon(r.level, g).setAttribute("transform", `translate(${x - 13} ${y - 13}) scale(1.625)`);
    const [dx, dy, anchor] = LABEL_AT[t.id] || [18, -3, "start"];
    label(g, x + dx, y + dy, t.name, { "text-anchor": anchor });
    label(g, x + dx, y + dy + 15, r.level_name, { "text-anchor": anchor, "font-size": 12, "font-weight": 500 });
    tip(g, `${t.name}, population ${t.population.toLocaleString("en")}\nFlood ${pct(r.probabilities.flood)}, wildfire ${firePct(r.probabilities.wildfire, state)}, shaking ${pct(r.probabilities.earthquake)}`);
  }

  const toggles = [["flood", "Flood forecast", true], ["fire", "Fire spread", true], ["quake", "Earthquake", true],
    ["routes", "Evacuation routes", true], ["roads", "Roads", true], ["stations", "Stations", false],
    ["satellite", `Satellite, ${state.verification.hours_after} h later`, false]];
  for (const [name, text, on] of toggles) {
    const line = el("label", undefined, $("toggles")), box = el("input", undefined, line);
    box.type = "checkbox";
    box.checked = on;
    line.append(text);
    const apply = () => groups[name].setAttribute("visibility", box.checked ? "visible" : "hidden");
    box.addEventListener("change", apply);
    apply();
  }
}

function legend(target, items) {
  for (const [text, draw] of items) {
    const li = el("li", undefined, target);
    draw(svg("svg", { viewBox: "0 0 24 14", "aria-hidden": "true" }, li));
    li.append(text);
  }
}
const swatch = (attrs) => (s) => svg("rect", { width: 24, height: 14, ...attrs }, s);
const strokeKey = (attrs) => (s) => svg("path", { d: "M0 7H24", fill: "none", ...attrs }, s);

function mapLegend(state) {
  const label = assumed(state) && `, ${assumed(state)}`;
  legend($("map-legend"), [
    ["Flood likely (central forecast)", swatch(HAZARD_FILL.floodLikely)],
    ["Flood possible (90th percentile)", swatch(HAZARD_FILL.floodPossible)],
    [`Fire, 50% or more${label}`, swatch(HAZARD_FILL.fireLikely)],
    [`Fire, 10% or more${label}`, swatch(HAZARD_FILL.firePossible)],
    ["Evacuation route", (s) => { strokeKey({ stroke: "#191919", "stroke-width": 5 })(s); strokeKey({ stroke: "#ffe27a", "stroke-width": 1.8, "stroke-dasharray": "6 4" })(s); }],
    ["Road closed", strokeKey({ stroke: "#191919", "stroke-width": 2, "stroke-dasharray": "3 5" })],
    ["Epicentre", (s) => svg("path", { d: star(12, 7, 7), fill: "var(--quake)" }, s)],
    ["Shelter", (s) => shelterMark(12, 7, svg("g", { transform: "translate(3.6 2.1) scale(.7)" }, s))],
    ...["river", "rain", "weather", "seismic"].map((kind) => [`${kind[0].toUpperCase()}${kind.slice(1)} station`, (s) => stationMark(kind, 12, 7, s)]),
    ["Seen by satellite", swatch(HAZARD_FILL.seen)],
  ]);
}

/* --- river chart --- */
function drawHydro(state, readings) {
  const chart = $("hydro"), W = 760, H = 270, m = { l: 34, r: 92, t: 12, b: 28 };
  const now = Date.parse(state.now) / 1000, f = state.flood;
  const past = readings.readings.map((r) => [r.time, r.value]).filter((p) => p[0] >= now - 48 * 3600);
  const known = f.forecasts.length > 0; // empty when the river or rain gauges are silent
  const mid = known ? [[now, f.stage_now_m], ...f.forecasts.map((q) => [now + q.lead_h * 3600, q.mid])] : [];
  const end = now + 12 * 3600, outcome = f.outcome.filter((p) => p[0] <= end);
  const top = Math.ceil(Math.max(f.bankfull_m, ...past.map((p) => p[1]), ...outcome.map((p) => p[1]), ...f.forecasts.map((q) => q.p90)) + 0.3);
  const x = (t) => m.l + (t - (now - 48 * 3600)) / (60 * 3600) * (W - m.l - m.r);
  const y = (v) => H - m.b - v / top * (H - m.t - m.b);
  const path = (pts) => pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join("");

  const step = top > 8 ? 2 : 1;
  for (let v = 0; v <= top; v += step) {
    svg("path", { d: `M${m.l} ${y(v)}H${W - m.r}`, stroke: "#e7e7e7" }, chart);
    svg("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end", "font-size": 12, fill: "#5c5c5c" }, chart, v);
  }
  for (let h = -48; h <= 12; h += 12)
    svg("text", { x: x(now + h * 3600), y: H - 8, "text-anchor": "middle", "font-size": 12, fill: "#5c5c5c" }, chart, h === 0 ? "now" : `${h > 0 ? "+" : "−"}${Math.abs(h)} h`);
  svg("path", { d: `M${x(now)} ${m.t}V${H - m.b}`, stroke: "#c2c2c2" }, chart);
  const band = [...mid.map((p, i) => [p[0], i ? f.forecasts[i - 1].p90 : p[1]]), ...mid.map((p, i) => [p[0], i ? f.forecasts[i - 1].p10 : p[1]]).reverse()];
  if (known) svg("path", { d: path(band) + "Z", fill: "var(--flood)", "fill-opacity": 0.15 }, chart);
  else svg("text", { x: x(now) - 8, y: m.t + 14, "text-anchor": "end", "font-size": 13, "font-weight": 600 }, chart, "No forecast without river and rain readings: flood risk unknown");
  svg("path", { d: `M${m.l} ${y(f.bankfull_m)}H${W - m.r}`, stroke: "#5c5c5c", "stroke-width": 1.5, "stroke-dasharray": "6 4" }, chart);
  svg("text", { x: W - m.r + 6, y: y(f.bankfull_m) + 4, "font-size": 12 }, chart, `Bankfull ${f.bankfull_m} m`);
  svg("path", { d: path(outcome), stroke: "#8a8a8a", "stroke-width": 2, fill: "none", "stroke-dasharray": "2 4" }, chart);
  svg("path", { d: path(past), stroke: "var(--flood-deep)", "stroke-width": 2, fill: "none", "stroke-linejoin": "round" }, chart);
  svg("path", { d: path(mid), stroke: "var(--flood)", "stroke-width": 2, fill: "none" }, chart);
  for (const p of mid.slice(1)) svg("circle", { cx: x(p[0]), cy: y(p[1]), r: 5, fill: "var(--flood)", stroke: "#fff", "stroke-width": 2 }, chart);

  const cross = svg("path", { stroke: "#191919", "stroke-width": 1, visibility: "hidden" }, chart);
  const hit = svg("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, chart);
  const nearest = (pts, t) => pts.reduce((a, b) => (Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a));
  const hide = () => { $("tip").hidden = true; cross.setAttribute("visibility", "hidden"); };
  hit.addEventListener("pointermove", (e) => {
    const box = chart.getBoundingClientRect();
    const t = now - 48 * 3600 + ((e.clientX - box.left) / box.width * W - m.l) / (W - m.l - m.r) * 60 * 3600;
    const pts = t > now ? mid.slice(1) : past;
    if (!pts.length) return hide();
    const p = nearest(pts, t), i = mid.indexOf(p) - 1;
    cross.setAttribute("d", `M${x(p[0])} ${m.t}V${H - m.b}`);
    cross.setAttribute("visibility", "visible");
    const when = new Date(p[0] * 1000).toISOString().slice(5, 16).replace("T", " ");
    const text = i >= 0 ? `${when} UTC\nForecast ${p[1].toFixed(2)} m\n80% range ${f.forecasts[i].p10.toFixed(2)} to ${f.forecasts[i].p90.toFixed(2)} m` : `${when} UTC\nMeasured ${p[1].toFixed(2)} m`;
    const b = $("tip");
    b.textContent = text; b.hidden = false;
    b.style.left = `${Math.min(e.clientX + 14, innerWidth - b.offsetWidth - 8)}px`;
    b.style.top = `${e.clientY + 14}px`;
  });
  hit.addEventListener("pointerleave", hide);

  legend($("hydro-legend"), [
    ["Measured", strokeKey({ stroke: "var(--flood-deep)", "stroke-width": 2 })],
    ["Forecast", (s) => { strokeKey({ stroke: "var(--flood)", "stroke-width": 2 })(s); svg("circle", { cx: 12, cy: 7, r: 4, fill: "var(--flood)" }, s); }],
    ["80% range", swatch({ fill: "var(--flood)", "fill-opacity": 0.15 })],
    ["What the simulation did next", strokeKey({ stroke: "#8a8a8a", "stroke-width": 2, "stroke-dasharray": "2 4" })],
  ]);
  table($("forecast"), ["Lead", "Forecast", "80% range", "Simulated outcome"],
    f.forecasts.map((q) => [`+${q.lead_h} h`, `${q.mid.toFixed(2)} m`, `${q.p10.toFixed(2)} to ${q.p90.toFixed(2)} m`, `${q.simulated_outcome.toFixed(2)} m`]), [1, 2, 3]);
}

/* --- text panels --- */
function table(target, head, rows, numeric = []) {
  const tr = el("tr", undefined, el("thead", undefined, target));
  head.forEach((h, i) => { el("th", h, tr, numeric.includes(i) ? "num" : "").scope = "col"; });
  const body = el("tbody", undefined, target);
  for (const row of rows) {
    const line = el("tr", undefined, body);
    row.forEach((cell, i) => {
      const td = el("td", undefined, line, numeric.includes(i) ? "num" : "");
      if (typeof cell === "function") cell(td); else td.textContent = cell;
    });
  }
}

function panels(state, alerts, region) {
  $("clock").textContent = `Drill time ${new Date(state.now).toUTCString().replace("GMT", "UTC")}, seed ${state.seed}` + (state.quick_models ? ", quick test models" : "");
  const list = $("alerts");
  if (!alerts.length) el("li", "No alerts.", list);
  for (const a of alerts) {
    const li = el("li", undefined, list);
    const row = el("div", undefined, li, "alert-row");
    badge(a.level, region.levels[a.level], row);
    el("p", a.headline.replace("EXERCISE: ", "").replace(/^./, (c) => c.toUpperCase()), li);
    const link = el("a", "CAP XML", row, "small");
    link.setAttribute("aria-label", `CAP 1.2 message for ${a.headline}`);
    link.href = `/api/alerts/${encodeURIComponent(a.identifier)}.xml`;
  }
  const names = Object.fromEntries(Object.values(region.nodes).map((n) => [n.id, n.name]));
  if (!state.routes.length) el("li", "No town needs to evacuate.", $("routes"));
  for (const r of state.routes) {
    const li = el("li", undefined, $("routes"));
    el("strong", names[r.town], li);
    li.append(r.shelter ? ` to ${names[r.shelter]}: ${r.km} km, ${Math.round(r.minutes)} min for ${r.people.toLocaleString("en")} people`
      : r.reason === "shelters_full" ? `: every shelter it can reach is full. Needs room for ${r.people.toLocaleString("en")} people.`
        : `: no open road to a shelter for ${r.people.toLocaleString("en")} people. Needs boats, air lift or local refuge.`);
    if (r.shelter && r.starts_in_hazard) li.append(". Leave before the hazard arrives.");
    if (r.warning) li.append(`${r.starts_in_hazard ? "" : "."} Uncertain: ${r.warning}.`);
  }
  for (const p of state.resources) {
    const given = Object.entries(p.allocation).map(([t, n]) => `${names[t]} ${n}`).join(", ");
    el("li", `${p.unit[0].toUpperCase()}${p.unit.slice(1)} (${p.available}): ${given || "none needed"}`, $("resources"));
  }
  const towns = [...state.towns].sort((a, b) => b.level - a.level || b.score - a.score);
  table($("towns"), ["Town", "Level", "Flood", "Wildfire", "Strong shaking", "Combined score"],
    towns.map((t) => [t.name, (td) => badge(t.level, t.level_name, td), pct(t.probabilities.flood),
      firePct(t.probabilities.wildfire, state), pct(t.probabilities.earthquake), t.score.toFixed(2)]), [2, 3, 4, 5]);

  const q = state.earthquake, w = state.wildfire, v = state.verification, counts = state.ingestion.counts;
  const worst = w.zones.length ? w.zones.reduce((a, b) => (b.fwi > a.fwi ? b : a)) : null; // no zones without weather
  const silent = Object.entries(state.sensors_without_data ?? {}); // absent in runs of older versions
  const rejected = Object.entries(counts).filter(([k]) => k !== "accepted");
  const facts = [
    ["Earthquake already under way", q ? `M${q.magnitude.toFixed(1)}` : "None",
      q ? `Alert ${q.alert_delay_s} s after origin. The simulated truth is M${q.true_magnitude}, ${q.epicentre_error_km} km away. This is warning, not prediction.` : "No associated picks. Silent seismometers would look the same."],
    ["Highest fire weather index", worst ? `${worst.fwi}, ${worst.class}` : "No data",
      worst ? `Zone ${worst.zone}. Modelled ignition chance today ${pct(worst.ignition_probability)}.` : "No usable weather readings: wildfire risk unknown."],
    ["Mean modelled burn", worst ? `${w.mean_burned_km2} km²` : "No data",
      worst ? `Over ${w.hours} h with ${w.wind_kmh} km/h wind, 40 runs of an uncalibrated spread model.` : w.wind_note],
    ["Sensor messages stored", state.ingestion.stored.toLocaleString("en"),
      `Rejected ${rejected.reduce((s, [, n]) => s + n, 0)}: ${rejected.map(([k, n]) => `${k.replaceAll("_", " ")} ${n}`).join(", ")}.`],
  ];
  if (v.forecast_iou) facts.push(["Flood forecast against satellite", `IoU ${v.forecast_iou.flood_likely.toFixed(2)} likely, ${v.forecast_iou.flood_possible.toFixed(2)} possible`,
    `Simulated pass ${v.hours_after} h later. 1 is a perfect overlap.`]);
  if (state.flood.rain_note) facts.push(["Flood forecast input", "Estimated", state.flood.rain_note]);
  if (silent.length) facts.push(["Sensors without usable data", String(silent.length),
    `${silent.map(([id, why]) => `${id} ${why}`).join(", ")}. Values that depend on them are estimated or unknown.`]);
  for (const [term, value, note] of facts) {
    const box = el("div", undefined, $("facts"));
    el("dt", term, box);
    const dd = el("dd", undefined, box);
    el("strong", value, dd);
    dd.append(note);
  }
}

async function main() {
  const names = ["river", "roads", "flood_forecast", "flood_observed", "fire_spread", "burned_observed", "epicentre", "catalogue"];
  const [region, state, alerts, readings, ...files] = await Promise.all([
    getJSON("/api/region"), getJSON("/api/state"), getJSON("/api/alerts"),
    getJSON("/api/readings?sensor=RIVER-1&variable=stage_m&limit=49"),
    ...names.map((n) => getJSON(`/api/layers/${n}`))]);
  const layers = Object.fromEntries(names.map((n, i) => [n, files[i].features]));
  setProjection(region);
  drawMap(region, state, layers);
  mapLegend(state);
  drawHydro(state, readings);
  panels(state, alerts.alerts, region);
}

main().catch((error) => {
  $("error").hidden = false;
  $("error").textContent = `Could not load the drill: ${error.message}`;
});
