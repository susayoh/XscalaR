import { describe, expect, it } from 'vitest';
import {
  analyzeImagePixels,
  blendContentAwareRgba,
  judgeUpscaledOutput,
  planAutoPipeline,
  rebalanceAutoWeights,
} from '../src/lib/auto-mode';

function makeSolidRgba(w: number, h: number, r: number, g: number, b: number): Uint8Array {
  const buf = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    buf[p] = r;
    buf[p + 1] = g;
    buf[p + 2] = b;
    buf[p + 3] = 255;
  }
  return buf;
}

function makeEdgeImage(w: number, h: number): Uint8Array {
  const buf = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = (y * w + x) * 4;
      const v = x < w / 2 ? 40 : 220;
      buf[p] = v;
      buf[p + 1] = v;
      buf[p + 2] = v;
      buf[p + 3] = 255;
    }
  }
  return buf;
}

describe('auto-mode', () => {
  it('classifies portraits, compressed JPEGs, illustrations, and general photos', () => {
    const flat = makeSolidRgba(64, 64, 120, 140, 160);
    const portrait = analyzeImagePixels(flat, 64, 64, { count: 2, smallestFacePx: 72, largestFacePx: 140 });
    expect(portrait.category).toBe('portrait');
    expect(portrait.hasFaces).toBe(true);

    // Blocky 8x8 JPEG-like grid
    const blocky = new Uint8Array(64 * 64 * 4);
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const p = (y * 64 + x) * 4;
        const bx = Math.floor(x / 8);
        const by = Math.floor(y / 8);
        const v = ((bx + by) % 2) * 140 + ((x % 2) * 4);
        blocky[p] = blocky[p + 1] = blocky[p + 2] = v;
        blocky[p + 3] = 255;
      }
    }
    const comp = analyzeImagePixels(blocky, 64, 64, null);
    expect(comp.jpegBlockiness).toBeGreaterThan(0.2);
    expect(comp.category).toBe('compressed');

    // Saturated flat-color illustration with bold black stripes/edges
    const illus = new Uint8Array(64 * 64 * 4);
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const p = (y * 64 + x) * 4;
        const band = x % 16 === 0;
        if (band) {
          illus[p] = 10; illus[p + 1] = 10; illus[p + 2] = 10;
        } else if (x < 32) {
          illus[p] = 240; illus[p + 1] = 80; illus[p + 2] = 90;
        } else {
          illus[p] = 40; illus[p + 1] = 170; illus[p + 2] = 240;
        }
        illus[p + 3] = 255;
      }
    }
    const illusProfile = analyzeImagePixels(illus, 64, 64, null);
    expect(illusProfile.category).toBe('illustration');
  });

  it('plans fast 4GB-safe routes respecting installed NCNN models and skipping slow DAT2', () => {
    const profile = {
      category: 'portrait' as const,
      width: 256,
      height: 256,
      hasFaces: true,
      faceCount: 1,
      smallestFacePx: 64,
      edgeDensity: 0.2,
      flatRatio: 0.5,
      jpegBlockiness: 0.05,
      noiseLevel: 0.05,
      saturationMean: 0.3,
      uniqueColorRatio: 0.5,
    };
    const plan = planAutoPipeline(profile, ['realesrgan-x4plus', 'ultramix-balanced-4x'], [
      '4xPurePhoto-RealPLSKR',
      '4x-UltraSharpV2_Lite',
    ]);
    expect(plan.primaryModel).toBe('4xPurePhoto-RealPLSKR');
    expect(plan.secondaryModel).toBe('4x-UltraSharpV2_Lite');
    expect(plan.faceRestore).toBe(true);
    expect(plan.faceRestoreModel).toBe('codeformer');
    expect(plan.primaryModel).not.toMatch(/dat2|UltraSharpV2$/i);

    // Sharp/large portrait faces keep faceRestore OFF so freckles & real skin texture stay intact
    const sharpPortrait = planAutoPipeline(
      { ...profile, smallestFacePx: 220 },
      ['realesrgan-x4plus'],
      ['4xPurePhoto-RealPLSKR', '4x-UltraSharpV2_Lite'],
    );
    expect(sharpPortrait.faceRestore).toBe(false);

    // Falls back gracefully when NCNN models are missing
    const compPlan = planAutoPipeline(
      { ...profile, category: 'compressed', hasFaces: false, faceCount: 0 },
      [],
      ['4xPurePhoto-RealPLSKR', '4x-UltraSharpV2_Lite'],
    );
    expect(compPlan.primaryModel).toBe('4xPurePhoto-RealPLSKR');
    expect(compPlan.faceRestore).toBe(false);
  });

  it('blends edges sharply while keeping flat areas faithful and clamping extreme halos', () => {
    const w = 16;
    const h = 16;
    const base = makeEdgeImage(w, h);
    const detail = new Uint8Array(base.length);
    for (let i = 0; i < w * h; i++) {
      const p = i * 4;
      // Add huge +100 spike everywhere to test both flat suppression and halo clamp
      detail[p] = Math.min(255, base[p] + 100);
      detail[p + 1] = Math.min(255, base[p + 1] + 100);
      detail[p + 2] = Math.min(255, base[p + 2] + 100);
      detail[p + 3] = 255;
    }

    const blended = blendContentAwareRgba(base, detail, w, h, {
      flatDetailWeight: 0.1,
      edgeDetailWeight: 0.8,
      maxDelta: 30,
    });
    // Flat interior pixel (x=1, y=8): delta clamped to 30 * 0.1 = 3 -> 43
    expect(blended[(8 * w + 1) * 4]).toBe(43);
    // Sharp edge pixel (x=8, y=8): delta clamped to 30 * 0.8 = 24 -> 244 (not 255!)
    expect(blended[(8 * w + 8) * 4]).toBe(244);
  });

  it('scores clean vs degraded outputs and triggers auto-rebalance on halos/noise', () => {
    const w = 32;
    const h = 32;
    const clean = makeEdgeImage(w, h);
    const cleanScore = judgeUpscaledOutput({
      inputRgba: clean,
      inputDownscaledOutRgba: clean,
      inW: w,
      inH: h,
      outSampleRgba: clean,
      outSW: w,
      outSH: h,
      category: 'photo',
    });
    expect(cleanScore.faithfulness).toBe(10);
    expect(cleanScore.overall).toBeGreaterThanOrEqual(8);

    // Create a ringing/haloed output
    const haloed = new Uint8Array(clean);
    for (let y = 1; y < h - 1; y++) {
      haloed[(y * w + w / 2 - 1) * 4] = 0;
      haloed[(y * w + w / 2 - 1) * 4 + 1] = 0;
      haloed[(y * w + w / 2 - 1) * 4 + 2] = 0;
      haloed[(y * w + w / 2) * 4] = 255;
      haloed[(y * w + w / 2) * 4 + 1] = 255;
      haloed[(y * w + w / 2) * 4 + 2] = 255;
      // Add smooth noise on left side
      for (let x = 2; x < 10; x++) {
        const n = ((x + y) % 2) * 18;
        const p = (y * w + x) * 4;
        haloed[p] = haloed[p + 1] = haloed[p + 2] = 40 + n;
      }
    }
    const badScore = judgeUpscaledOutput({
      inputRgba: clean,
      inputDownscaledOutRgba: haloed,
      inW: w,
      inH: h,
      outSampleRgba: haloed,
      outSW: w,
      outSH: h,
      category: 'photo',
    });
    expect(badScore.artifactSafety).toBeLessThan(cleanScore.artifactSafety);
    expect(badScore.overall).toBeLessThan(cleanScore.overall);

    const reb = rebalanceAutoWeights(
      { ...badScore, artifactSafety: 5.5, edgeHaloRatio: 0.25 },
      { flatDetailWeight: 0.25, edgeDetailWeight: 0.7, maxDelta: 42 },
    );
    expect(reb.adjusted).toBe(true);
    expect(reb.weights.edgeDetailWeight).toBeLessThan(0.7);
    expect(reb.weights.maxDelta).toBeLessThan(42);
  });
});
