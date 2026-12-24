// Records the README demo from the real, running app. Needs Node, Playwright and ffmpeg:
//   uvicorn app.main:app --port 8000    then    node docs/record_demo.js
// Each frame is held for a chosen time, so the wait for the model is shortened. Answers are not edited.
const { chromium } = require('playwright');
const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const URL = process.env.DEMO_URL || 'http://localhost:8000';
const frames = fs.mkdtempSync(path.join(os.tmpdir(), 'demo-'));
const list = [];

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 960, height: 640 }, deviceScaleFactor: 2 });
  await page.goto(URL);
  await page.addStyleTag({ content: `
    #caption { order: 99; background: #58a6ff; color: #0d1117; font-size: 18px; font-weight: 600; text-align: center; padding: 12px; }
    .msg { animation: none !important; }` });
  await page.evaluate(() => document.body.append(Object.assign(document.createElement('div'), { id: 'caption' })));

  const caption = text => page.evaluate(t => { document.getElementById('caption').textContent = t; }, text);
  const hold = async seconds => {
    const file = path.join(frames, `${list.length}.png`);
    await page.screenshot({ path: file });
    list.push({ file, seconds });
  };
  const ask = async question => {
    const input = page.locator('#question-input');
    for (let i = 4; i < question.length + 4; i += 4) {
      await input.fill(question.slice(0, i));
      await hold(0.08);
    }
    await hold(0.5);
    await input.press('Enter');
    await hold(1.2);
    await page.locator('.msg.loading').waitFor({ state: 'detached', timeout: 120000 });
  };

  await caption('Ask an IB science question. Pick a subject and level.');
  await hold(2);
  await page.selectOption('#subject-select', 'chemistry');
  await hold(0.7);
  await page.selectOption('#level-select', 'HL');
  await hold(0.7);
  await ask('Explain how a catalyst increases the rate of a reaction');

  await caption('The answer follows the command term and cites numbered sources.');
  await hold(6);
  await caption('Open a source to check the answer against the original text.');
  await page.locator('details summary').first().click();
  await page.locator('details').first().scrollIntoViewIfNeeded();
  await hold(5);

  await caption('Ask something the sources do not cover...');
  await ask('What caused the First World War?');
  await caption('...and it refuses instead of making something up.');
  await hold(4.5);
  await browser.close();

  const concat = path.join(frames, 'list.txt');
  // ffmpeg ignores the last duration unless the last file is repeated
  fs.writeFileSync(concat, list.map(f => `file '${f.file}'\nduration ${f.seconds}`).join('\n') + `\nfile '${list.at(-1).file}'\n`);
  const input = ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', concat];
  execFileSync('ffmpeg', [...input, '-vf', 'fps=25,format=yuv420p', '-c:v', 'libx264', '-crf', '20', '-movflags', '+faststart', path.join(__dirname, 'demo.mp4')]);
  execFileSync('ffmpeg', [...input, '-vf', 'fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none', path.join(__dirname, 'images', 'demo.gif')]);
  fs.rmSync(frames, { recursive: true });
})().catch(e => { console.error(e); process.exit(1); });
