// node test.js
const assert = require('assert'), { Net, spirals } = require('./neural-net.js');

// the learning rule matches slopes measured by nudging each weight
{
  const net = new Net([2, 5, 4, 1], 3), pts = spirals(20, 5), h = 1e-5;
  const loss = () => pts.reduce((s, [x, y, c]) => { const p = net.predict(x, y); return s - Math.log(c ? p : 1 - p); }, 0);
  const before = net.save(); net.train(pts, 0); // rate 0: works out the slopes, changes nothing
  net.layers.forEach((l, k) => { for (let i = 0; i < l.w.length; i++) { const w = before[k][i]; l.w[i] = w + h; const up = loss(); l.w[i] = w - h; const down = loss(); l.w[i] = w; assert(Math.abs((up - down) / (2 * h) - l.grad[i]) < 1e-4, 'slope is wrong'); } });
}
// it learns, and it also works on points it has never seen
for (const seed of [1, 2, 3]) {
  const net = new Net([2, 24, 24, 1], seed), seen = spirals(300, seed), unseen = spirals(1000, seed + 100), start = net.accuracy(unseen);
  for (let i = 0; i < 1500; i++) net.train(seen);
  const end = net.accuracy(unseen); console.log(`seed ${seed}: ${(start * 100).toFixed(1)}% before training, ${(end * 100).toFixed(1)}% after, on 1,000 unseen points`);
  assert(end > 0.97);
}
console.log('neural-playground: all tests passed');
