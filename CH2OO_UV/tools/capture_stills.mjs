// Save the final frame of each live canvas to public/figures/<slide id>-<n>.jpg.
// Used for thumbnails and printing. Run after `npm run build` if an animated slide changes:
//   node tools/capture_stills.mjs            (needs Playwright with Chromium)
import { readFileSync, mkdirSync } from 'node:fs'
import { createRequire } from 'node:module'
const { chromium } = createRequire(import.meta.url)('playwright')

const root = new URL('..', import.meta.url).pathname
const { slides } = JSON.parse(readFileSync(root + 'src/slides.json', 'utf8'))
mkdirSync(root + 'public/figures', { recursive: true })

const browser = await chromium.launch()
// with reduced motion the animations draw their finished state
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, reducedMotion: 'reduce' })
for (const s of slides.filter((x) => x.still)) {
  await page.setContent(`<style>body{margin:0}iframe{border:0}</style>${s.html}`)
  await page.waitForTimeout(800)
  const frames = await page.locator('iframe').all()
  for (const [i, f] of frames.entries()) {
    const path = `${root}public/figures/${s.id}-${i + 1}.jpg`
    await f.screenshot({ path, quality: 88, type: 'jpeg' })
    console.log('wrote', path)
  }
}
await browser.close()
