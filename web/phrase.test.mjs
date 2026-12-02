import assert from 'node:assert/strict';
import { test } from 'node:test';
import { phraseText, phraseTokens } from './phrase.js';

test('custom phrases accept plain text and normalize spacing', () => {
  assert.equal(phraseText('  Hello\t Mint '), 'Hello Mint');
  assert.throws(() => phraseText(''), /English letters/);
  assert.throws(() => phraseText('Hey №1'), /English letters/);
});

test('segmentation chooses the best total score, not the longest first token', () => {
  const vocabulary = [['▁AT', -5], ['▁A', -1], ['T', -1]];
  assert.deepEqual(phraseTokens('at', vocabulary), ['▁A', 'T']);
  assert.throws(() => phraseTokens('mint', vocabulary), /cannot spell/);
});
