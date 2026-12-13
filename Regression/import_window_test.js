// Usage: node import_window_test.js   -- checks for the "Fit rows" window, the constant model and the model-list CSV import
const assert = require('assert'), fs = require('fs'), R = require('./regression.js');
assert.deepStrictEqual(R.parseRowWindow('last 10', 30), { start: 21, end: 30, count: 10 });
assert.deepStrictEqual(R.parseRowWindow('8-13', 20), { start: 8, end: 13, count: 6 });
assert.deepStrictEqual(R.parseRowWindow('rows 3 to 99', 10), { start: 3, end: 10, count: 8 });
assert.deepStrictEqual(R.parseRowWindow('first 4', 10), { start: 1, end: 4, count: 4 });
assert.strictEqual(R.parseRowWindow('', 5), null);
for (const bad of ['abc', '50-60', '5-2']) assert.throws(() => R.parseRowWindow(bad, 10), bad);
const ys = [1, 2, 3, 10];
assert.strictEqual(R.fitConstantStat([1, 2, 3, 4], ys, { stat: 'mean' }).c, 4);
assert.strictEqual(R.fitConstantStat([1, 2, 3, 4], ys, { stat: 'median' }).c, 2.5);
assert.strictEqual(R.fitConstantStat([1, 2, 3, 4], ys, { stat: 'last' }).c, 10);
assert.strictEqual(R.fitConstantStat([1], [5], { stat: 'fixed', value: 0 }).c, 0);
assert.throws(() => R.fitConstantStat([1], [5], { stat: 'fixed', value: NaN }));
// mean-or-zero constant: expected-regret choice between the mean and 0
{
  const near0 = [0.3, -0.2, 0.1, -0.4, 0.25, -0.1, 0.05, 0.15];
  const far = [10.3, 9.8, 10.1, 9.6, 10.25, 9.9, 10.05, 10.15];
  const xs8 = [1, 2, 3, 4, 5, 6, 7, 8];
  assert.strictEqual(R.fitConstantStat(xs8, near0, { stat: 'mean-or-zero' }).c, 0);
  assert.strictEqual(R.fitConstantStat(xs8, far, { stat: 'mean-or-zero' }).c, far.reduce((a, v) => a + v, 0) / 8);
  assert.strictEqual(R.fitConstantStat([1, 2], [5, 7], { stat: 'mean-or-zero' }).c, 6);   // too few rows: plain mean
  assert.strictEqual(R.fitConstantStat([1, 2, 3], [5, 5, 5], { stat: 'mean-or-zero' }).c, 5); // no spread, not 0: plain mean
  assert.strictEqual(R.fitConstantStat([1, 2, 3], [0, 0, 0], { stat: 'mean-or-zero' }).c, 0);
  assert.strictEqual(R.fitConstantStat(xs8, near0, { stat: 'mean' }).c, near0.reduce((a, v) => a + v, 0) / 8); // plain mean unchanged
}

const text = 'id,title,modelType,degree,final_model\n0,"A, with comma",spline,,quadratic fit on last 12 rows\n1,B,continuous,1,linear on all rows\n2,C,persistence,,constant = median of last 20 rows\n3,D,power,,power fit on rows 8-13\n';
const p = R.parseModelListCsv(text);
assert.deepStrictEqual([p[0].title, p[0].modelType, p[0].degree, p[0].window], ['A, with comma', 'continuous', 2, 'last 12']);
assert.deepStrictEqual([p[1].modelType, p[1].degree, p[1].window], ['continuous', 1, '']);
assert.deepStrictEqual([p[2].modelType, p[2].constant.stat, p[2].window], ['constant-stat', 'median', 'last 20']);
assert.deepStrictEqual([p[3].modelType, p[3].window], ['power', '8-13']);
if (fs.existsSync('final_model_list.csv')) { const all = R.parseModelListCsv(fs.readFileSync('final_model_list.csv', 'utf8')); assert.strictEqual(all.length, 44); console.log('final_model_list.csv: 44 picks,', all.filter(x => x.window).length, 'with a fit window'); }
console.log('all import/window checks passed');
