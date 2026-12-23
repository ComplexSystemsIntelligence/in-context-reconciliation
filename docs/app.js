(() => {
  const D = window.DATA, NS = "http://www.w3.org/2000/svg", $ = (i) => document.getElementById(i);
  const C = { ink: "#14303f", soft: "#4b6370", line: "#dbe4e8", net: "#0072b2", meas: "#d55e00", bal: "#009e73", ctx: "#7b8c96" };
  const el = (p, t, a = {}, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt !== undefined) e.textContent = txt; p.appendChild(e); return e; };
  const h = (p, t, txt, c) => { const e = document.createElement(t); if (txt !== undefined) e.textContent = txt; if (c) e.className = c; p.appendChild(e); return e; };
  const tip = $("tip");
  const showTip = (x, y, title, rows) => {
    tip.replaceChildren(); h(tip, "strong", title);
    rows.forEach(([v, n, col]) => { const d = h(tip, "div"); if (col) h(d, "i").style.borderColor = col; h(d, "b", v); h(d, "span", n); });
    tip.hidden = false; const r = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth - r.width - 8, x + 14)) + "px";
    tip.style.top = (y + r.height + 24 > innerHeight ? y - r.height - 12 : y + 14) + "px";
  };
  const hideTip = () => { tip.hidden = true; };
  const table = (id, head, rows) => { const t = h($(id), "table"), a = h(h(t, "thead"), "tr"), b = h(t, "tbody"); head.forEach((x) => h(a, "th", x).scope = "col"); rows.forEach((r) => { const q = h(b, "tr"); r.forEach((x) => h(q, "td", x)); }); };

  /* ---------- heater demo ---------- */
  (() => {
    const s = $("demo"), W = 620, H = 520, L = 58, R = 14, T = 14, B = 50, x0 = 1.05, x1 = 2.95, y0 = 38, y1 = 72, sg = [0.04, 0.8];
    const X = (v) => L + (v - x0) / (x1 - x0) * (W - L - R), Y = (v) => H - B - (v - y0) / (y1 - y0) * (H - T - B);
    const iX = (p) => x0 + (p - L) / (W - L - R) * (x1 - x0), iY = (p) => y0 + (H - B - p) / (H - T - B) * (y1 - y0);
    [1.5, 2, 2.5].forEach((v) => { el(s, "line", { x1: X(v), x2: X(v), y1: T, y2: H - B, stroke: C.line }); el(s, "text", { x: X(v), y: H - B + 20, "text-anchor": "middle" }, v.toFixed(1)); });
    [40, 50, 60, 70].forEach((v) => { el(s, "line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: C.line }); el(s, "text", { x: L - 9, y: Y(v) + 5, "text-anchor": "end" }, v); });
    el(s, "text", { x: (L + W - R) / 2, y: H - 8, "text-anchor": "middle" }, "Flow, kg/s"); el(s, "text", { x: 14, y: (H - B) / 2, transform: `rotate(-90 14 ${(H - B) / 2})`, "text-anchor": "middle" }, "Outlet temperature, °C");
    D.demo.H.forEach(([a, b]) => { if (a > x0 && a < x1 && b > y0 && b < y1) el(s, "circle", { cx: X(a), cy: Y(b), r: 3, fill: C.ctx, opacity: .38 }); });
    const inside = (a, b) => a >= x0 && a <= x1 && b >= y0 && b <= y1;
    const line = (pts) => pts.filter((p) => inside(...p)).map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).join("");
    const curve = []; for (let v = x0; v <= x1; v += .01) curve.push([v, 20 + 60 / v]);
    el(s, "path", { d: line(curve), fill: "none", stroke: C.bal, "stroke-width": 2.5 });
    el(s, "path", { d: line(D.demo.T.g.map((g, i) => [g, D.demo.T.nu[i]]).filter((p) => p[0] >= 1.25 && p[0] <= 2.85)), fill: "none", stroke: C.net, "stroke-width": 2, "stroke-dasharray": "6 5" });
    el(s, "text", { x: X(1.33), y: Y(68.6), class: "strong" }, "energy balance");
    const l1 = el(s, "line", { stroke: C.net, "stroke-width": 2 }), l2 = el(s, "line", { stroke: C.bal, "stroke-width": 2 });
    const pn = el(s, "circle", { r: 7, fill: C.net, stroke: "#fff", "stroke-width": 2 }), pb = el(s, "circle", { r: 7, fill: C.bal, stroke: "#fff", "stroke-width": 2 });
    const grab = el(s, "circle", { r: 24, fill: "transparent", class: "grab", tabindex: 0, role: "slider", "aria-label": "Reading, move with the arrow keys", "aria-valuemin": x0, "aria-valuemax": x1 });
    const pm = el(s, "circle", { r: 9, fill: C.meas, stroke: "#fff", "stroke-width": 2, "pointer-events": "none" });
    const at = (t, g, v) => { const n = g.length - 1, u = Math.max(0, Math.min(n - 1e-6, (v - g[0]) / (g[n] - g[0]) * n)), i = Math.floor(u); return t[i] + (u - i) * (t[i + 1] - t[i]); };
    let y = [2.13, 53.2];
    const out = $("readout");
    const draw = () => {
      const nT = at(D.demo.T.nu, D.demo.T.g, y[0]), sT = at(D.demo.T.s, D.demo.T.g, y[0]), nF = at(D.demo.F.nu, D.demo.F.g, y[1]), sF = at(D.demo.F.s, D.demo.F.g, y[1]);
      const p = [y[0] - Math.min(1, (sg[0] / sF) ** 2) * (y[0] - nF), y[1] - Math.min(1, (sg[1] / sT) ** 2) * (y[1] - nT)];
      let q = p.slice();
      for (let k = 0; k < 30; k++) { const J = [q[1] - 20, q[0]], g = q[0] * (q[1] - 20) - 60, lin = g + J[0] * (p[0] - q[0]) + J[1] * (p[1] - q[1]), den = (J[0] * sg[0]) ** 2 + (J[1] * sg[1]) ** 2; q = [p[0] - sg[0] ** 2 * J[0] * lin / den, p[1] - sg[1] ** 2 * J[1] * lin / den]; }
      const set = (e, a) => { for (const k in a) e.setAttribute(k, a[k]); };
      set(pm, { cx: X(y[0]), cy: Y(y[1]) }); set(grab, { cx: X(y[0]), cy: Y(y[1]), "aria-valuenow": y[0].toFixed(2), "aria-valuetext": `flow ${y[0].toFixed(2)}, temperature ${y[1].toFixed(1)}` });
      set(pn, { cx: X(p[0]), cy: Y(p[1]) }); set(pb, { cx: X(q[0]), cy: Y(q[1]) });
      set(l1, { x1: X(y[0]), y1: Y(y[1]), x2: X(p[0]), y2: Y(p[1]) }); set(l2, { x1: X(p[0]), y1: Y(p[1]), x2: X(q[0]), y2: Y(q[1]) });
      out.replaceChildren(); [["Reading", y], ["Corrected by the network", p], ["On the balance", q]].forEach(([n, v]) => { h(out, "dt", n); h(out, "dd", v[0].toFixed(2) + " kg/s"); h(out, "dd", v[1].toFixed(1) + " °C"); });
    };
    const move = (e) => { const m = s.getScreenCTM().inverse(), p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m); y = [Math.max(1.25, Math.min(2.8, iX(p.x))), Math.max(40, Math.min(69, iY(p.y)))]; draw(); };
    grab.addEventListener("pointerdown", (e) => { grab.setPointerCapture(e.pointerId); grab.addEventListener("pointermove", move); });
    grab.addEventListener("pointerup", () => grab.removeEventListener("pointermove", move)); grab.addEventListener("pointercancel", () => grab.removeEventListener("pointermove", move));
    grab.addEventListener("keydown", (e) => { const d = { ArrowLeft: [-.02, 0], ArrowRight: [.02, 0], ArrowUp: [0, .3], ArrowDown: [0, -.3] }[e.key]; if (!d) return; e.preventDefault(); y = [Math.max(1.25, Math.min(2.8, y[0] + d[0])), Math.max(40, Math.min(69, y[1] + d[1]))]; draw(); });
    draw();
  })();

  /* ---------- accuracy ---------- */
  const S = [["Classical", "classical method", C.ctx, "2 4"], ["Linear", "linear fit", C.meas, "9 5"], ["Gaussian process", "Gaussian process fitted to the plant", C.bal, "14 3 3 3"], ["TabPFN", "pretrained network (TabPFN)", C.net, ""]];
  const range = ["nominal", "double", "triple"], regimes = [["all", "All 17 balances known"], ["mass", "Only mass balances known"], ["none", "No balances known"]];
  const key = (box, items) => items.forEach(([, n, c, d]) => { const p = h($(box), "span"), v = el(p, "svg", { viewBox: "0 0 30 12", "aria-hidden": "true" }); d === null ? el(v, "rect", { x: 7, y: 0, width: 14, height: 12, fill: c }) : el(v, "line", { x1: 0, x2: 30, y1: 6, y2: 6, stroke: c, "stroke-width": 3, "stroke-dasharray": d }); h(p, "span", n); });
  key("reconLegend", S);
  regimes.forEach(([k, title], idx) => {
    const f = h($("recon"), "figure"); h(f, "h3", title);
    const W = 380, H = 330, L = 40, R = 16, T = 12, B = 46, v0 = .6, v1 = 1.8, X = (i) => L + 34 + i * (W - L - R - 68) / 2, Y = (v) => H - B - (v - v0) / (v1 - v0) * (H - T - B), s = el(f, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title + ", remaining error for three operating ranges" });
    [.6, .8, 1, 1.2, 1.4, 1.6, 1.8].forEach((v) => { el(s, "line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: v === 1 ? C.ink : C.line, "stroke-width": v === 1 ? 1.5 : 1 }); el(s, "text", { x: L - 8, y: Y(v) + 5, "text-anchor": "end" }, v.toFixed(1)); });
    if (idx < 2) el(s, "text", { x: W - R, y: Y(1) - 7, "text-anchor": "end", class: "strong" }, "raw reading");
    range.forEach((r, i) => el(s, "text", { x: X(i), y: H - B + 20, "text-anchor": "middle" }, r)); el(s, "text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, "operating range");
    S.forEach(([n, , c, d]) => {
      const v = D.recon[k].map((r) => r[n]), up = v.map((q, i) => X(i) + " " + Y(q[2])), lo = v.map((q, i) => X(i) + " " + Y(q[1])).reverse();
      el(s, "path", { d: "M" + up.concat(lo).join("L") + "Z", fill: c, opacity: .13 }); el(s, "path", { d: "M" + v.map((q, i) => X(i) + " " + Y(q[0])).join("L"), fill: "none", stroke: c, "stroke-width": 2.5, "stroke-dasharray": d });
      v.forEach((q, i) => el(s, "circle", { cx: X(i), cy: Y(q[0]), r: 4.5, fill: c, stroke: "#fff", "stroke-width": 1.5 }));
    });
    const hair = el(s, "line", { y1: T, y2: H - B, stroke: C.ink, "stroke-width": 1, visibility: "hidden" });
    range.forEach((r, i) => {
      const z = el(s, "rect", { x: X(i) - 50, y: T, width: 100, height: H - T - B, fill: "transparent", tabindex: 0, "aria-label": `${title}, ${r} range: ` + S.map(([n]) => `${n} ${D.recon[k][i][n][0].toFixed(3)}`).join(", ") });
      const on = (x, y) => { hair.setAttribute("x1", X(i)); hair.setAttribute("x2", X(i)); hair.setAttribute("visibility", "visible"); showTip(x, y, r[0].toUpperCase() + r.slice(1) + " range", S.concat([["Kumo-S", "second pretrained network (Kumo)", null]]).map(([n, l, c]) => [D.recon[k][i][n][0].toFixed(3), l, c]).sort((a, b) => b[0] - a[0])); };
      z.addEventListener("pointermove", (e) => on(e.clientX, e.clientY)); z.addEventListener("focus", () => { const b = z.getBoundingClientRect(); on(b.right, b.top + 30); });
      ["pointerleave", "blur"].forEach((t) => z.addEventListener(t, () => { hair.setAttribute("visibility", "hidden"); hideTip(); }));
    });
  });
  const cols = ["Classical", "Linear", "Quadratic", "Gaussian process", "TabPFN", "Kumo-S"];
  table("reconTable", ["Known balances", "Range", ...cols.map((c) => c === "Kumo-S" ? "Kumo Tabular (small)" : c)], regimes.flatMap(([k, t]) => range.map((r, i) => [t, r, ...cols.map((c) => D.recon[k][i][c][0].toFixed(3))])));

  /* ---------- faults ---------- */
  const F = [["Balance-based test", "balance-based test", C.ctx, null], ["Linear fit", "linear fit", C.meas, null], ["TabPFN", "pretrained network (TabPFN)", C.net, null]];
  key("faultLegend", F);
  const bars = (id, q, max, step, ref) => {
    const s = $(id), W = 480, H = 300, L = 48, R = 8, T = 22, B = 46, Y = (v) => H - B - v / max * (H - T - B), g = (W - L - R) / 3, w = 34;
    for (let v = 0; v <= max + 1e-9; v += step) { el(s, "line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: v ? C.line : C.ink }); el(s, "text", { x: L - 8, y: Y(v) + 5, "text-anchor": "end" }, Math.round(v * 100) + "%"); }
    if (ref) { el(s, "line", { x1: L, x2: W - R, y1: Y(ref), y2: Y(ref), stroke: C.ink, "stroke-dasharray": "5 4" }); }
    range.forEach((r, i) => {
      const cx = L + g * (i + .5); el(s, "text", { x: cx, y: H - B + 20, "text-anchor": "middle" }, r);
      F.forEach(([n, l, c], j) => {
        const v = D.faults[n][i][q], x = cx + (j - 1) * (w + 3) - w / 2, top = Math.min(Y(v), H - B - 1.5);
        el(s, "path", { d: `M${x} ${H - B}V${top + 3}q0 -3 3 -3h${w - 6}q3 0 3 3V${H - B}Z`, fill: c });
        el(s, "text", { x: x + w / 2, y: top - 5, "text-anchor": "middle", class: "strong halo" }, (v * 100).toFixed(q === "alarm" ? 1 : 0));
        const z = el(s, "rect", { x: x - 1, y: T, width: w + 2, height: H - T - B, fill: "transparent" });
        z.addEventListener("pointermove", (e) => showTip(e.clientX, e.clientY, r[0].toUpperCase() + r.slice(1) + " range", [[(v * 100).toFixed(1) + "%", l, c]])); z.addEventListener("pointerleave", hideTip);
      });
    });
    el(s, "text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, "operating range");
  };
  bars("nonred", "nonred", .8, .2); bars("alarm", "alarm", .15, .05, .05);
  const pc = (v) => (v * 100).toFixed(1) + "%";
  table("faultTable", ["Test", "Range", "False alarms", "Detected, unchecked sensors", "Correct sensor named, checked sensors"], F.flatMap(([n, l]) => range.map((r, i) => { const v = D.faults[n][i]; return [l, r, pc(v.alarm), pc(v.nonred), pc(v.red)]; })));

  /* ---------- joint ---------- */
  (() => {
    const s = $("jointChart"), W = 900, L = 270, R = 30, T = 34, row = 38, lim = Math.max(.02, ...D.joint.map((d) => Math.max(Math.abs(d.diff[1]), Math.abs(d.diff[2])))) * 1.08, X = (v) => L + (v + lim) / (2 * lim) * (W - L - R), base = T + row * D.joint.length;
    el(s, "rect", { x: X(-.01), y: T - 8, width: X(.01) - X(-.01), height: base - T + 8, fill: "#eaf1f3" });
    [-.03, -.02, -.01, 0, .01, .02, .03].filter((v) => Math.abs(v) < lim).forEach((v) => { el(s, "line", { x1: X(v), x2: X(v), y1: T - 8, y2: base, stroke: v ? C.line : C.ink }); el(s, "text", { x: X(v), y: base + 20, "text-anchor": "middle" }, v ? (v > 0 ? "+" : "−") + Math.abs(v).toFixed(2) : "0"); });
    el(s, "text", { x: X(0) - 12, y: 14, "text-anchor": "end" }, "one sensor at a time is better"); el(s, "text", { x: X(0) + 12, y: 14 }, "joint model is better");
    el(s, "text", { x: X(0), y: base + 44, "text-anchor": "middle" }, "difference in remaining error");
    D.joint.forEach((d, i) => {
      const y = T + row * (i + .5); el(s, "text", { x: L - 14, y: y + 5, "text-anchor": "end", class: "strong" }, `${d.case}, ${range[d.m - 1]} range`);
      el(s, "line", { x1: X(d.diff[1]), x2: X(d.diff[2]), y1: y, y2: y, stroke: C.net, "stroke-width": 3 }); el(s, "circle", { cx: X(d.diff[0]), cy: y, r: 6.5, fill: C.net, stroke: "#fff", "stroke-width": 2 });
      const z = el(s, "rect", { x: L, y: y - row / 2, width: W - L - R, height: row, fill: "transparent" });
      z.addEventListener("pointermove", (e) => showTip(e.clientX, e.clientY, `${d.case}, ${range[d.m - 1]} range`, [[d.conditionals.toFixed(3), "one sensor at a time"], [d.joint.toFixed(3), "joint model"], [d.linear.toFixed(3), "linear fit"]])); z.addEventListener("pointerleave", hideTip);
    });
    s.setAttribute("viewBox", `0 0 ${W} ${base + 54}`);
    const big = Math.max(...D.joint.map((d) => Math.abs(d.diff[0])));
    $("jointTake").textContent = `On average the two differ by at most ${big.toFixed(3)}, far less than either gains over the linear fit when balances are missing. Asking about one sensor at a time gives up no practical accuracy. When the balances are known it also needs far fewer queries, one per sensor.`;
    table("jointTable", ["Known balances", "Range", "Runs", "Linear fit", "One sensor at a time", "Joint model", "Mean difference"], D.joint.map((d) => [d.case, range[d.m - 1], d.n, d.linear.toFixed(3), d.conditionals.toFixed(3), d.joint.toFixed(3), `${d.diff[0].toFixed(4)} (${d.diff[1].toFixed(4)} to ${d.diff[2].toFixed(4)})`.replaceAll("-", "−")]));
  })();
})();
