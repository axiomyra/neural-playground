// A small neural network written from scratch: no libraries, about 80 lines.
// It learns to tell two tangled spirals apart from their x, y position alone.
const NeuralNet = (() => {
  // repeatable random numbers, so the same seed always gives the same run
  const rng = seed => () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

  // n points as [x, y, class], shared between two spirals
  function spirals(n, seed = 1, noise = 0.03, turns = 1.25) {
    const r = rng(seed), points = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2, t = Math.sqrt(r()), radius = 0.1 + 0.85 * t, angle = t * Math.PI * 2 * turns + c * Math.PI;
      points.push([radius * Math.cos(angle) + (r() - 0.5) * 2 * noise, radius * Math.sin(angle) + (r() - 0.5) * 2 * noise, c]);
    }
    return points;
  }

  class Net {
    // sizes such as [2, 24, 24, 1]: inputs, hidden layers, output
    constructor(sizes = [2, 24, 24, 1], seed = 1) {
      const r = rng(seed);
      this.sizes = sizes; this.steps = 0;
      this.layers = sizes.slice(1).map((out, l) => {
        const inp = sizes[l], size = (inp + 1) * out, w = new Float64Array(size); // the last weight in each row is the bias
        for (let i = 0; i < size; i++) w[i] = (r() * 2 - 1) * Math.sqrt(6 / (inp + out)) * (l ? 1 : 3);
        return { inp, out, w, grad: new Float64Array(size), m: new Float64Array(size), v: new Float64Array(size) };
      });
      this.values = sizes.map(s => new Float64Array(s));
      this.errors = sizes.map(s => new Float64Array(s));
    }

    // chance, from 0 to 1, that the point belongs to class 1
    predict(x, y) {
      const V = this.values; V[0][0] = x; V[0][1] = y;
      this.layers.forEach(({ inp, out, w }, l) => {
        const last = l === this.layers.length - 1;
        for (let o = 0; o < out; o++) {
          const row = o * (inp + 1); let sum = w[row + inp];
          for (let i = 0; i < inp; i++) sum += w[row + i] * V[l][i];
          V[l + 1][o] = last ? 1 / (1 + Math.exp(-sum)) : Math.tanh(sum);
        }
      });
      return V[V.length - 1][0];
    }

    // one learning step over all points (backpropagation, then an Adam update); returns the average loss
    train(points, rate = 0.01) {
      const { layers, values: V, errors: E } = this; let loss = 0;
      layers.forEach(l => l.grad.fill(0));
      for (const [x, y, c] of points) {
        const p = this.predict(x, y);
        loss -= Math.log(Math.max(1e-12, c ? p : 1 - p));
        E[layers.length][0] = p - c;
        for (let l = layers.length - 1; l >= 0; l--) {
          const { inp, out, w, grad } = layers[l];
          if (l) E[l].fill(0);
          for (let o = 0; o < out; o++) {
            const e = E[l + 1][o], row = o * (inp + 1);
            for (let i = 0; i < inp; i++) { grad[row + i] += e * V[l][i]; if (l) E[l][i] += e * w[row + i]; }
            grad[row + inp] += e;
          }
          if (l) for (let i = 0; i < inp; i++) E[l][i] *= 1 - V[l][i] * V[l][i];
        }
      }
      const t = ++this.steps, a = 0.9, b = 0.999;
      for (const { w, grad, m, v } of layers) for (let i = 0; i < w.length; i++) {
        const g = grad[i] / points.length;
        m[i] = a * m[i] + (1 - a) * g; v[i] = b * v[i] + (1 - b) * g * g;
        w[i] -= rate * (m[i] / (1 - a ** t)) / (Math.sqrt(v[i] / (1 - b ** t)) + 1e-8);
      }
      return loss / points.length;
    }

    accuracy(points) { return points.filter(([x, y, c]) => (this.predict(x, y) > 0.5) === !!c).length / points.length; }
    save() { return this.layers.map(l => l.w.slice()); }
    load(weights) { weights.forEach((w, i) => this.layers[i].w.set(w)); return this; }
  }
  return { Net, spirals };
})();
if (typeof module !== 'undefined') module.exports = NeuralNet;
