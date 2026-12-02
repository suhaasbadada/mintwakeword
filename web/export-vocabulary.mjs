// Read the needed protobuf fields from the checksum-verified ModelProto.
import { readFileSync, writeFileSync } from 'node:fs';

function* fields(bytes) {
  let offset = 0;
  function integer() {
    let value = 0, shift = 0;
    while (offset < bytes.length && shift <= 63) {
      const octet = bytes[offset++];
      value += (octet & 127) * 2 ** shift;
      if (octet < 128) return value;
      shift += 7;
    }
    throw new Error('Invalid SentencePiece model');
  }
  while (offset < bytes.length) {
    const tag = integer(), wire = tag & 7, field = tag >>> 3;
    if (wire === 0) yield [field, integer()];
    else {
      const size = wire === 2 ? integer() : wire === 5 ? 4 : wire === 1 ? 8 : -1;
      if (size < 0 || size > bytes.length - offset) throw new Error('Invalid SentencePiece field');
      const end = offset + size;
      yield [field, bytes.subarray(offset, end)];
      offset = end;
    }
  }
}

const [input, output] = process.argv.slice(2);
const model = [...fields(readFileSync(input))];
const trainer = new Map(fields(model.find(([id]) => id === 2)[1]));
if ((trainer.get(3) ?? 1) !== 1) throw new Error('Expected a unigram tokenizer');
const vocabulary = model.filter(([id]) => id === 1).map(([, bytes]) => new Map(fields(bytes)))
  .filter(piece => (piece.get(3) ?? 1) === 1)
  .map(piece => [piece.get(1).toString('utf8'), piece.get(2).readFloatLE()])
  .filter(([token]) => /^[A-Z▁]+$/.test(token));
if (!vocabulary.length) throw new Error('No English tokens found');
writeFileSync(output, JSON.stringify(vocabulary));
