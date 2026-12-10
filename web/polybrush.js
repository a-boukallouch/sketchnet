/* PolyBrush en JavaScript : contours (Canny), chaînage, longueur d'arc, splines cubiques.
   Port fidèle du paquet Python polybrush. Utilisé par le mode « photo » de SketchNet. */
function toGray(d, W, H){
  const g = new Float32Array(W*H);
  for (let i=0, p=0; i<W*H; i++, p+=4) g[i] = 0.299*d[p] + 0.587*d[p+1] + 0.114*d[p+2];
  return g;
}
const K = [1,4,6,4,1], KS = 16;
function smooth(g, W, H){
  const a = new Float32Array(W*H), b = new Float32Array(W*H);
  for (let y=0; y<H; y++) for (let x=0; x<W; x++){
    let s=0; for (let k=-2; k<=2; k++){ const xx = Math.min(W-1, Math.max(0, x+k)); s += K[k+2]*g[y*W+xx]; }
    a[y*W+x] = s/KS;
  }
  for (let y=0; y<H; y++) for (let x=0; x<W; x++){
    let s=0; for (let k=-2; k<=2; k++){ const yy = Math.min(H-1, Math.max(0, y+k)); s += K[k+2]*a[yy*W+x]; }
    b[y*W+x] = s/KS;
  }
  return b;
}
function gradient(g, W, H){
  const gx = new Float32Array(W*H), gy = new Float32Array(W*H);
  for (let y=0; y<H; y++) for (let x=0; x<W; x++){
    const i = y*W+x;
    gx[i] = x===0 ? g[i+1]-g[i] : x===W-1 ? g[i]-g[i-1] : (g[i+1]-g[i-1])/2;
    gy[i] = y===0 ? g[i+W]-g[i] : y===H-1 ? g[i]-g[i-W] : (g[i+W]-g[i-W])/2;
  }
  return [gx, gy];
}
function magnitude(gx, gy){
  const m = new Float32Array(gx.length);
  for (let i=0; i<gx.length; i++) m[i] = Math.hypot(gx[i], gy[i]);
  return m;
}
const T1 = Math.tan(Math.PI/8), T2 = Math.tan(3*Math.PI/8);
function nms(mag, gx, gy, W, H){
  const out = new Float32Array(W*H);
  for (let y=1; y<H-1; y++) for (let x=1; x<W-1; x++){
    const i = y*W+x, ax = Math.abs(gx[i]), ay = Math.abs(gy[i]);
    let dx, dy;
    if (ax < 1e-12){ dx = 0; dy = 1; }
    else { const r = ay/ax;
      if (r < T1){ dx = 1; dy = 0; }
      else if (r > T2){ dx = 0; dy = 1; }
      else { dx = 1; dy = (gx[i]*gy[i] >= 0) ? 1 : -1; } }
    const a = mag[(y+dy)*W + (x+dx)], b = mag[(y-dy)*W + (x-dx)];
    out[i] = (mag[i] > a && mag[i] >= b) ? mag[i] : 0;
  }
  return out;
}
function hysteresis(m, W, H, low, high){
  const out = new Uint8Array(W*H), stack = [];
  for (let i=0; i<m.length; i++) if (m[i] >= high){ out[i] = 1; stack.push(i); }
  while (stack.length){
    const i = stack.pop(), y = (i/W)|0, x = i%W;
    for (let dy=-1; dy<=1; dy++) for (let dx=-1; dx<=1; dx++){
      if (!dx && !dy) continue;
      const ny = y+dy, nx = x+dx;
      if (ny<0 || nx<0 || ny>=H || nx>=W) continue;
      const j = ny*W+nx;
      if (!out[j] && m[j] >= low){ out[j] = 1; stack.push(j); }
    }
  }
  return out;
}
function seuilSimple(m, high){
  const out = new Uint8Array(m.length);
  for (let i=0; i<m.length; i++) out[i] = m[i] >= high ? 1 : 0;
  return out;
}
function quantile(arr, q){
  const s = Float32Array.from(arr); s.sort();
  return s[Math.min(s.length-1, Math.max(0, Math.round(q*(s.length-1))))];
}
/* voisins : directs d'abord, diagonales ensuite */
const NB = [[-1,0],[1,0],[0,-1],[0,1],[-1,-1],[-1,1],[1,-1],[1,1]];
function walk(start, edges, seen, W, H){
  seen[start] = 1;
  const path = [start];
  let y = (start/W)|0, x = start%W;
  for (;;){
    let next = -1;
    for (const [dy, dx] of NB){
      const ny = y+dy, nx = x+dx;
      if (ny<0 || nx<0 || ny>=H || nx>=W) continue;
      const j = ny*W+nx;
      if (edges[j] && !seen[j]){ next = j; break; }
    }
    if (next < 0) break;
    seen[next] = 1; path.push(next);
    y = (next/W)|0; x = next%W;
  }
  return path;
}
function traceChains(edges, W, H, minLen){
  const seen = new Uint8Array(W*H), chains = [];
  for (let i=0; i<W*H; i++){
    if (!edges[i] || seen[i]) continue;
    const aller = walk(i, edges, seen, W, H);
    const retour = walk(i, edges, seen, W, H);
    const c = retour.slice().reverse().concat(aller.slice(1));
    if (c.length >= minLen) chains.push(c);
  }
  chains.sort((a, b) => b.length - a.length);
  return chains;
}
function selectNodes(chain, step, W){
  const idx = [];
  for (let i=0; i<chain.length; i+=step) idx.push(i);
  if (idx[idx.length-1] !== chain.length-1) idx.push(chain.length-1);
  return idx.map(i => { const p = chain[i]; return [p%W, (p/W)|0]; });
}
function arcLength(nodes){
  const t = new Float64Array(nodes.length);
  for (let k=1; k<nodes.length; k++)
    t[k] = t[k-1] + Math.hypot(nodes[k][0]-nodes[k-1][0], nodes[k][1]-nodes[k-1][1]);
  return t;
}
/* Thomas, version normalisée */
function thomas(sub, diag, sup, rhs){
  const n = diag.length, c = new Float64Array(n), d = new Float64Array(n), z = new Float64Array(n);
  if (n > 1) c[0] = sup[0]/diag[0];
  d[0] = rhs[0]/diag[0];
  for (let i=1; i<n; i++){
    const m = diag[i] - sub[i]*c[i-1];
    if (i < n-1) c[i] = sup[i]/m;
    d[i] = (rhs[i] - sub[i]*d[i-1])/m;
  }
  z[n-1] = d[n-1];
  for (let i=n-2; i>=0; i--) z[i] = d[i] - c[i]*z[i+1];
  return z;
}
function curvatures(t, y){
  const n = t.length-1;
  const sub = new Float64Array(n+1), diag = new Float64Array(n+1),
        sup = new Float64Array(n+1), rhs = new Float64Array(n+1);
  diag[0] = 1; diag[n] = 1;
  const h = new Float64Array(n), d = new Float64Array(n);
  for (let k=0; k<n; k++){ h[k] = t[k+1]-t[k]; d[k] = (y[k+1]-y[k])/h[k]; }
  for (let k=1; k<n; k++){
    sub[k] = h[k-1]; diag[k] = 2*(h[k-1]+h[k]); sup[k] = h[k]; rhs[k] = 6*(d[k]-d[k-1]);
  }
  return thomas(sub, diag, sup, rhs);
}
function Spline(t, y){ this.t = t; this.y = y; this.z = curvatures(t, y); }
Spline.prototype.at = function(te){
  const t = this.t, y = this.y, z = this.z, n = t.length-1;
  let lo = 0, hi = n;
  while (lo < hi){ const mid = (lo+hi+1)>>1; if (t[mid] <= te) lo = mid; else hi = mid-1; }
  const k = Math.min(Math.max(lo, 0), n-1);
  const h = t[k+1]-t[k], g = t[k+1]-te, dr = te-t[k];
  const A = y[k]/h - z[k]*h/6, B = y[k+1]/h - z[k+1]*h/6;
  return (z[k]*g*g*g + z[k+1]*dr*dr*dr)/(6*h) + A*g + B*dr;
};
function makeCurve(nodes){
  const t = arcLength(nodes);
  const xs = nodes.map(p => p[0]), ys = nodes.map(p => p[1]);
  return { nodes, t, L: t[t.length-1], sx: new Spline(t, xs), sy: new Spline(t, ys) };
}
function samplePoints(c, densite){
  const n = Math.max(2, Math.round(c.L*densite));
  const pts = new Float64Array(n*2);
  for (let i=0; i<n; i++){
    const te = c.t[0] + (c.L*i)/(n-1);
    pts[2*i] = c.sx.at(te); pts[2*i+1] = c.sy.at(te);
  }
  return pts;
}
function avgColor(data, W, H, nodes){
  let r=0, g=0, b=0;
  for (const [x, y] of nodes){
    const xi = Math.min(W-1, Math.max(0, Math.round(x))), yi = Math.min(H-1, Math.max(0, Math.round(y)));
    const p = (yi*W+xi)*4; r += data[p]; g += data[p+1]; b += data[p+2];
  }
  const k = nodes.length;
  return [r/k, g/k, b/k];
}


/* Traits sombres : pour un dessin au trait, on extrait le trait lui-même au lieu de ses deux bords.
   Seuil sur l'obscurité, puis amincissement de Zhang-Suen jusqu'à un pixel d'épaisseur. */
function darkLines(d, W, H, q){
  const g = smooth(toGray(d, W, H), W, H), dark = new Float32Array(W*H);
  for (let i=0; i<W*H; i++) dark[i] = 255 - g[i];
  const t = Math.max(70, quantile(dark, q));
  const m = new Uint8Array(W*H);
  for (let i=0; i<W*H; i++) m[i] = dark[i] >= t ? 1 : 0;
  for (let x=0; x<W; x++){ m[x] = 0; m[(H-1)*W+x] = 0; }
  for (let y=0; y<H; y++){ m[y*W] = 0; m[y*W+W-1] = 0; }
  let changed = true;
  const del = [];
  while (changed){
    changed = false;
    for (let pass=0; pass<2; pass++){
      del.length = 0;
      for (let y=1; y<H-1; y++) for (let x=1; x<W-1; x++){
        const i = y*W+x; if (!m[i]) continue;
        const p2=m[i-W], p3=m[i-W+1], p4=m[i+1], p5=m[i+W+1], p6=m[i+W], p7=m[i+W-1], p8=m[i-1], p9=m[i-W-1];
        const B = p2+p3+p4+p5+p6+p7+p8+p9;
        if (B < 2 || B > 6) continue;
        const seq = [p2,p3,p4,p5,p6,p7,p8,p9,p2]; let A = 0;
        for (let k=0; k<8; k++) if (!seq[k] && seq[k+1]) A++;
        if (A !== 1) continue;
        if (pass === 0 ? (p2*p4*p6 || p4*p6*p8) : (p2*p4*p8 || p2*p6*p8)) continue;
        del.push(i);
      }
      if (del.length){ changed = true; for (const i of del) m[i] = 0; }
    }
  }
  return m;
}
