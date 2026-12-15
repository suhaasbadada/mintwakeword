import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

function processor(live = false) {
  const messages = [];
  const port = {postMessage: data => messages.push(data)};
  let Processor;
  runInNewContext(readFileSync(new URL('./mic-worklet.js', import.meta.url), 'utf8'), {
    AudioWorkletProcessor: class { constructor() { this.port = port; } },
    registerProcessor: (_, ctor) => { Processor = ctor; },
  });
  return {mic: new Processor({processorOptions: {live}}), port, messages};
}

test('Finish emits the remaining microphone samples exactly once', () => {
  const {mic, port, messages} = processor();
  mic.process([[new Float32Array(1024).fill(0.25)]]);
  mic.process([[Float32Array.of(0.5, -0.5, 2)]]);
  port.onmessage({data: 'finish'});
  port.onmessage({data: 'finish'});
  assert.equal(mic.process([[Float32Array.of(0.25)]]), false);
  assert.equal(messages.length, 2);
  assert.equal(messages[0].length, 1024);
  assert.deepEqual(Array.from(messages[1].tail), [0.5, -0.5, 1]);
});

test('live processing releases capacity on ack and stops on a stalled consumer', () => {
  const {mic, port, messages} = processor(true);
  const block = [[new Float32Array(1024)]];
  for (let i = 0; i < 50; i++) {
    assert.equal(mic.process(block), true);
    port.onmessage({data: 'ack'});
  }
  for (let i = 0; i < 16; i++) assert.equal(mic.process(block), true);
  assert.equal(mic.process(block), false);
  assert.equal(messages.at(-1), 'overload');
  assert.equal(mic.process(block), false);
  assert.equal(messages.length, 67);
});
