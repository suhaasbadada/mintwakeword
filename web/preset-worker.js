import { createKeywordSpotter, initKWSModule } from '@sherpaw/kws/core';
import { loadData } from '@sherpaw/preloader';
import { phraseText, phraseTokens } from './phrase.js';

let spotter, active, vocabulary, delivered = 0;
const downloadError = 'Could not load the speech model. Check your connection and try again.';

async function load(name) {
  try {
    const response = await fetch(new URL(name, import.meta.url));
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await (name.endsWith('.json') ? response.json() : response.arrayBuffer());
  } catch (cause) { throw new Error(downloadError, {cause}); }
}

self.onmessage = async ({data}) => {
  try {
    const {samples} = data;
    const phrase = phraseText(data.phrase);
    const pronunciation = phraseText(data.pronunciation || phrase).toUpperCase();
    vocabulary ??= await load('preset-vocabulary.json');
    if (active !== pronunciation) {
      const keywords = [{label: 'wake', matches: [{tokens: phraseTokens(pronunciation, vocabulary)}]}];
      if (!spotter) {
        const [module, data, metadata] = await Promise.all([
          initKWSModule().catch(cause => { throw new Error(downloadError, {cause}); }),
          load('preset-model.data'), load('preset-model.json'),
        ]);
        loadData({module, data, metadata});
        const model = {encoder: '/encoder.onnx', decoder: '/decoder.onnx', joiner: '/joiner.onnx', tokens: '/tokens.txt'};
        spotter = createKeywordSpotter(module, {model, keywords});
      } else await spotter.setKeywords(keywords);
      active = pronunciation;
    }
    if (!samples) {
      spotter.reset();
      delivered = 0;
      return self.postMessage({ready: true});
    }
    if (data.kind === 'replay') {
      spotter.reset();
      delivered = 0;
      const padded = new Float32Array(samples.length + 8000);
      padded.set(samples);
      const events = [];
      for (let offset = 0; offset < padded.length; offset += 1600) {
        const end = Math.min(padded.length, offset + 1600);
        if (spotter.processAudio(padded.subarray(offset, end), 16000).some(hit => hit.label === 'wake')) {
          events.push({emitted_s: end / 16000});
          break;
        }
      }
      self.postMessage({report: {duration_s: samples.length / 16000, phrase, events}});
      return;
    }
    delivered += samples.length;
    const events = spotter.processAudio(samples, 16000)
      .filter(hit => hit.label === 'wake').map(() => ({emitted_s: delivered / 16000}));
    self.postMessage({report: {duration_s: delivered / 16000, phrase, events}});
  } catch (error) { self.postMessage({error: String(error.message ?? error)}); }
};
