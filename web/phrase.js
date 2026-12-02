export function phraseText(input) {
  const text = input.trim().replace(/\s+/g, ' ');
  if (!/^[A-Za-z]+(?: [A-Za-z]+)*$/.test(text) || text.length > 64) {
    throw new Error('Use up to 64 English letters and spaces, like “Hello Mint”.');
  }
  return text;
}

// Maximum-weight segmentation for the pinned SentencePiece unigram model.
export function phraseTokens(input, pieces) {
  const text = '▁' + phraseText(input).toUpperCase().replaceAll(' ', '▁');
  const scores = Array(text.length + 1).fill(-Infinity);
  const back = Array(text.length + 1);
  scores[0] = 0;
  for (let start = 0; start < text.length; start++) {
    if (!Number.isFinite(scores[start])) continue;
    for (const [token, weight] of pieces) {
      if (!text.startsWith(token, start)) continue;
      const end = start + token.length, score = scores[start] + weight;
      if (score > scores[end]) {
        scores[end] = score;
        back[end] = token;
      }
    }
  }
  if (!back[text.length]) throw new Error('The speech model cannot spell this phrase. Try another spelling.');
  const tokens = [];
  for (let end = text.length; end > 0; end -= back[end].length) tokens.push(back[end]);
  return tokens.reverse();
}
