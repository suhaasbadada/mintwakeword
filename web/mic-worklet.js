class MintMic extends AudioWorkletProcessor {
  buffer = new Float32Array(1024);
  used = 0;
  finished = false;

  constructor(options) {
    super();
    this.live = options?.processorOptions?.live;
    this.pending = 0;
    this.port.onmessage = ({data}) => {
      if (data === 'ack' && this.pending) this.pending--;
      if (data !== 'finish' || this.finished) return;
      this.finished = true;
      const tail = this.buffer.slice(0, this.used);
      this.port.postMessage({tail}, [tail.buffer]);
    };
  }

  process(inputs) {
    if (this.finished) return false;
    for (const value of inputs[0]?.[0] ?? []) {
      this.buffer[this.used++] = Math.max(-1, Math.min(1, value));
      if (this.used === this.buffer.length) {
        // Bound even the MessagePort queue when the main thread stalls.
        if (this.live && ++this.pending > 16) {
          this.finished = true;
          this.port.postMessage('overload');
          return false;
        }
        this.port.postMessage(this.buffer, [this.buffer.buffer]);
        this.buffer = new Float32Array(1024);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor('mint-mic', MintMic);
