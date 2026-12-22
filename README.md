# Neural Playground

A small neural network, written from scratch in plain JavaScript, that learns to separate two spirals live in your browser.

**Try it:** https://axiomyra.github.io/neural-playground/

## Use it in your code

```js
const { Net, spirals } = require('./neural-net.js');

const net = new Net([2, 24, 24, 1]);
const points = spirals(300);          // [x, y, class]
for (let i = 0; i < 1500; i++) net.train(points);
console.log(net.accuracy(spirals(1000, 99)));
```

## Test it

```
node test.js
```

In the tests, three separate networks each score above 97% on 1,000 points they were not trained on. The tests also check the learning rule against slopes measured by hand. All test data is made up.

## Limits

It is made for learning and demos. For real work, use a full machine learning library.

## Licence

MIT. Made by [Axiomyra](https://www.axiomyra.workers.dev).
