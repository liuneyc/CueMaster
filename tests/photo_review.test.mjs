// Run with Node.js 22.24 or newer: node --test tests/photo_review.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import {initialReview, reviewEdited, reviewBalls, confirmedBalls, moveReviewBall, mergeRecognizedBalls} from '../web/vision.ts';

const table = {length: 2, width: 1, radius: 0.02};
const result = {detections: [
  {label: 'cue', xNorm: 0.25, yNorm: 0.25},
  {label: '9', xNorm: 0.75, yNorm: 0.5, pending: true},
  {label: '9', xNorm: 0.5, yNorm: 0.75, pending: true},
]};

test('pending balls keep their own positions through exclusion, relabeling and import', () => {
  let review = initialReview(result);
  assert.equal(reviewEdited(review), false);
  assert.deepEqual(review.labels, ['0', '', '']);
  review = moveReviewBall(review, {id: 2, x: 1.125, y: 0.375}, table);
  assert.equal(reviewEdited(review), true);
  review.labels = ['0', 'skip', '9'];
  assert.deepEqual(reviewBalls(review, table).map(b => b.id), [0, 2]);
  const draft = mergeRecognizedBalls([], confirmedBalls(review, table), table);
  assert.deepEqual(draft.balls, [{id: 0, x: 0.5, y: 0.75}, {id: 9, x: 1.125, y: 0.375}]);
  review.labels[1] = '1';
  assert.deepEqual(confirmedBalls(review, table)[1], {id: 1, x: 1.5, y: 0.5});
  review.positions = initialReview(result).positions;
  assert.deepEqual(confirmedBalls(review, table)[2], {id: 9, x: 1, y: 0.25});
});

test('changing the long edge rotates edited centers and preserves the original reference', () => {
  const review = initialReview(result);
  const coords = [[0.5,0.75], [1.5,0.75], [1.5,0.25], [0.5,0.25]];
  for (let turns = 0; turns < 4; turns++) {
    const rotated = {...review, turns};
    const {x,y} = reviewBalls(rotated, table)[0];
    assert.deepEqual([x,y], coords[turns]);
    const moved = {id: 1, x: 0.875, y: 0.375};
    assert.deepEqual(reviewBalls(moveReviewBall(rotated, moved, table), table)[1], moved);
  }
  assert.equal(reviewEdited(review), false);
});
