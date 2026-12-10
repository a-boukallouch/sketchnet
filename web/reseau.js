/* Le réseau en JavaScript — étape 15.
 *
 * Même calcul que SketchCNN en PyTorch, réécrit à la main. Les poids arrivent dans `Wt`,
 * déjà décodés en Float32Array par la page.
 *
 * Convention de rangement, identique à PyTorch :
 *   une carte (C, H, W) est à plat, canal par canal : inp[c*H*W + y*W + x]
 *   un noyau de conv (O, C, 3, 3) est à plat : w[(o*C + c)*9 + ky*3 + kx]
 *   une couche pleine (O, I) est à plat, ligne par ligne : w[o*I + i]
 *
 * La page vérifie toute seule ton travail au chargement : elle compare tes sorties à
 * celles calculées par PyTorch sur six dessins. Le badge en haut doit afficher un écart
 * inférieur à 1e-5.
 */

/* Convolution 3x3 avec remplissage 1, comme nn.Conv2d(C, O, 3, padding=1).
   Entrée : inp de longueur C*H*W. Sortie : un Float32Array de longueur O*H*W.
   Les pixels hors de l'image comptent pour zéro : on restreint simplement les bornes. */
function conv3(inp, C, H, W, w, b, O){
  const out = new Float32Array(O*H*W);
  for (let o = 0; o < O; o++){
    const ob = o*H*W;
    out.fill(b[o], ob, ob + H*W);                       // chaque carte part de son biais
    for (let c = 0; c < C; c++){
      const ib = c*H*W, wb = (o*C + c)*9;
      for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++){
        const wv = w[wb + ky*3 + kx];
        const dy = ky - 1, dx = kx - 1;                   // décalage de ce coefficient
        const y0 = Math.max(0, -dy), y1 = Math.min(H, H - dy);
        const x0 = Math.max(0, -dx), x1 = Math.min(W, W - dx);
        for (let y = y0; y < y1; y++){
          const orow = ob + y*W, irow = ib + (y + dy)*W + dx;
          for (let x = x0; x < x1; x++) out[orow + x] += wv * inp[irow + x];
        }
      }
    }
  }
  return out;
}

/* Met à zéro les valeurs négatives, sur place, et renvoie le tableau. */
const relu = a => { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; return a; };

/* Max-pool 2x2, pas de 2, comme nn.MaxPool2d(2). Sortie (C, H>>1, W>>1). */
function pool2(inp, C, H, W){
  const h = H >> 1, w = W >> 1, out = new Float32Array(C*h*w);
  for (let c = 0; c < C; c++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){
    const i = c*H*W + 2*y*W + 2*x;
    out[c*h*w + y*w + x] = Math.max(inp[i], inp[i + 1], inp[i + W], inp[i + W + 1]);
  }
  return out;
}

/* Couche pleine : O sorties, chacune somme de w[o*I + i] * inp[i], plus le biais. */
function dense(inp, w, b, O){
  const I = inp.length, out = new Float32Array(O);
  for (let o = 0; o < O; o++){
    let s = b[o];
    const r = o*I;
    for (let i = 0; i < I; i++) s += w[r + i] * inp[i];
    out[o] = s;
  }
  return out;
}

/* L'enchaînement complet de SketchCNN, à partir d'un dessin 28x28 à plat.
   Renvoie { logits, a1, a2 } : les logits, et les cartes des deux premières couches. */
function forward(x){
  const a1 = relu(conv3(x, 1, 28, 28, Wt["conv1.weight"], Wt["conv1.bias"], 16));
  const a2 = relu(conv3(pool2(a1, 16, 28, 28), 16, 14, 14, Wt["conv2.weight"], Wt["conv2.bias"], 32));
  const a3 = relu(conv3(pool2(a2, 32, 14, 14), 32, 7, 7, Wt["conv3.weight"], Wt["conv3.bias"], 64));
  const f = pool2(a3, 64, 7, 7);                         // 64 x 3 x 3 = 576, aplati dans l'ordre PyTorch
  const h = relu(dense(f, Wt["fc1.weight"], Wt["fc1.bias"], 128));   // dropout : rien en évaluation
  const logits = dense(h, Wt["fc2.weight"], Wt["fc2.bias"], Wt["fc2.bias"].length);
  return { logits, a1, a2 };
}

/* Probabilités à partir des logits, avec une température T.
   On soustrait le maximum avant l'exponentielle, sinon exp() déborde. */
function softmax(z, T){
  const t = T || 1, m = Math.max(...z);
  const e = Array.from(z, v => Math.exp((v - m) / t));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}
