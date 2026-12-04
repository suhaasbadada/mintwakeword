// Run against the built local site with Node and Playwright installed.
const assert = require('node:assert/strict');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const url = new URL(process.argv[2] || 'http://127.0.0.1:8873/');
assert.ok(['localhost', '127.0.0.1', '[::1]'].includes(url.hostname), 'smoke runs only on localhost');

function silence() {
  const buffer = Buffer.alloc(44 + 32000);
  buffer.write('RIFF');
  buffer.writeUInt32LE(buffer.length - 8, 4);
  buffer.write('WAVEfmt ', 8);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(1, 22);
  buffer.writeUInt32LE(16000, 24);
  buffer.writeUInt32LE(32000, 28);
  buffer.writeUInt16LE(2, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write('data', 36);
  buffer.writeUInt32LE(buffer.length - 44, 40);
  return {name: 'silence.wav', mimeType: 'audio/wav', buffer};
}

async function main() {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_BIN || undefined});
  try {
    const context = await browser.newContext();
    const uploads = [];
    context.on('request', request => {
      if (request.method() !== 'GET' || request.postData()) uploads.push(request.url());
    });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url.href);
    const status = page.locator('#status');
    const generate = page.getByRole('button', {name: 'Generate .wake'});
    const phrase = page.locator('#phrase');
    const phones = page.locator('#phones');
    const waitForStatus = async () => {
      await page.waitForFunction(() => {
        const status = document.querySelector('#status');
        return status.hasAttribute('data-error') || /^(Generated\.|Test complete\.)/.test(status.textContent);
      }, null, {timeout: 100000});
      return status.textContent();
    };
    const artifact = async () => page.evaluate(async () => {
      const buf = await (await fetch(document.querySelector('#downloadWake').href)).arrayBuffer();
      return Array.from(new Uint8Array(buf));
    });

    await phrase.fill('Hey Mycroft');
    assert.equal(await phones.inputValue(), '');
    await generate.click();
    assert.match(await waitForStatus(), /^Generated\./);
    assert.equal(await page.locator('#usedPhones').textContent(), 'Flite phones used: hh ey m ih k r ax f t');
    const automatic = await artifact();
    assert.equal(Buffer.from(automatic.slice(0, 5)).toString(), 'MWAK\x01');
    await page.locator('#testReference').click();
    assert.equal(await waitForStatus(), 'Test complete.');
    assert.equal(await page.locator('#verdict').textContent(), '1 wake event');
    assert.match(await page.locator('#metrics').textContent(), /Cutoff 2$/);

    await phones.fill('hh ey m ih k r ax f t');
    await generate.click();
    assert.match(await waitForStatus(), /^Generated\./);
    assert.deepEqual(await artifact(), automatic);
    await phones.fill('v y uw g l ae s');
    await generate.click();
    assert.match(await waitForStatus(), /^Generated\./);
    assert.equal(await page.locator('#usedPhones').textContent(), 'Flite phones used: v y uw g l ae s');
    assert.notDeepEqual(await artifact(), automatic);

    await page.locator('#wav').setInputFiles(silence());
    await page.locator('#testFile').click();
    assert.equal(await waitForStatus(), 'Test complete.');
    assert.equal(await page.locator('#verdict').textContent(), 'No wake detected');

    // Exercise MediaRecorder with a synthetic silent stream, never a real mic.
    await page.evaluate(() => {
      navigator.mediaDevices.getUserMedia = async () => {
        const ctx = new AudioContext();
        const destination = ctx.createMediaStreamDestination();
        const source = ctx.createConstantSource();
        source.offset.value = 0;
        source.connect(destination);
        source.start();
        const track = destination.stream.getAudioTracks()[0];
        window.smokeTrack = track;
        window.smokeContext = ctx;
        await ctx.resume();
        return destination.stream;
      };
    });
    await page.locator('#record').click();
    assert.equal(await waitForStatus(), 'Test complete.');
    assert.equal(await page.locator('#verdict').textContent(), 'No wake detected');
    assert.equal(await page.evaluate(async () => {
      await window.smokeContext.close();
      return window.smokeTrack.readyState;
    }), 'ended');

    await phones.fill('');
    await phrase.fill('Hey, Mycroft');
    await generate.click();
    assert.match(await waitForStatus(), /ASCII letters and spaces/);
    await phrase.fill('Hey Nova');
    await generate.click();
    assert.match(await waitForStatus(), /^Generated\./);
    assert.equal(await page.locator('#usedPhones').textContent(), 'Flite phones used: hh ey n ow v ax');
    assert.deepEqual(uploads, []);
    assert.deepEqual(errors, []);
    console.log(`Synthetic browser smoke passed: typed Mycroft (${automatic.length} bytes), reference hit, override parity and change, WAV and fake-mic silence misses, track stopped, invalid input recovery, no uploads.`);
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
