// A live session owns its microphone and never creates a recording or playback URL.
export async function listen({stop, microphone, feed, ready, hit}) {
  const context = new AudioContext({sampleRate: 16000});
  const controller = new AbortController();
  const {signal} = controller;
  let stream, node, source, failure;
  const done = new Promise(resolve => signal.addEventListener('abort', resolve, {once: true}));
  const finish = () => controller.abort();
  function fail(error) {
    if (signal.aborted) return;
    failure = error;
    finish();
  }
  function checkVisibility() {
    if (document.hidden) finish();
  }
  stop.addEventListener('click', finish, {signal});
  window.addEventListener('pagehide', finish, {signal});
  document.addEventListener('visibilitychange', checkVisibility, {signal});
  function release() {
    stream?.getTracks().forEach(track => track.stop());
  }
  signal.addEventListener('abort', release, {once: true});

  async function start() {
    checkVisibility();
    signal.throwIfAborted();
    await context.resume();
    await feed(undefined, signal);
    stream = await microphone(context, signal);
    // A browser permission prompt can resolve after Stop and even after a retry.
    if (signal.aborted) return release();
    if (context.sampleRate !== 16000) throw new Error('This browser did not provide 16 kHz microphone audio.');
    source = context.createMediaStreamSource(stream);
    node = new AudioWorkletNode(context, 'mint-mic', {
      channelCount: 1, channelCountMode: 'explicit', processorOptions: {live: true},
    });
    for (const track of stream.getAudioTracks()) {
      track.onended = () => fail(new Error('Microphone disconnected.'));
    }
    node.onprocessorerror = () => fail(new Error('Microphone audio processing stopped unexpectedly.'));
    // Serialize requests to the single worker. The processor caps outstanding
    // blocks at one second, including messages still in transit.
    let pending = Promise.resolve();
    node.port.onmessage = ({data}) => {
      if (data === 'overload') return fail(new Error('Audio processing fell behind. Close other busy tabs and retry.'));
      pending = pending.then(async () => {
        if (signal.aborted) return;
        const {report} = await feed(data, signal);
        if (signal.aborted) return;
        node.port.postMessage('ack');
        for (const event of report.events) hit(event);
      }).catch(fail);
    };
    source.connect(node).connect(context.destination);
    ready();
  }

  start().catch(fail);
  await done;
  if (node) {
    node.port.onmessage = null;
    node.port.close();
    node.disconnect();
  }
  source?.disconnect();
  await context.close();
  if (failure) throw failure;
}
