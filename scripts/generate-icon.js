const fs = require('fs');
const path = require('path');
const sharp = require('sharp');

const BUILD_DIR = path.join(__dirname, '..', 'build');
const SIZES = [16, 24, 32, 48, 64, 128, 256];

const SVG = `<?xml version="1.0" encoding="UTF-8"?>
<svg width="512" height="512" viewBox="0 0 512 512" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="glow" cx="50%" cy="18%" r="76%">
      <stop offset="0%" stop-color="#2E2A25"/>
      <stop offset="100%" stop-color="#141311"/>
    </radialGradient>
    <linearGradient id="accent" x1="138" y1="376" x2="386" y2="128" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#C45B3A"/>
      <stop offset="55%" stop-color="#D97757"/>
      <stop offset="100%" stop-color="#E5A93C"/>
    </linearGradient>
    <linearGradient id="borderGrad" x1="32" y1="32" x2="480" y2="480" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#D97757" stop-opacity="0.78"/>
      <stop offset="50%" stop-color="#3E3A33" stop-opacity="0.95"/>
      <stop offset="100%" stop-color="#D4A853" stop-opacity="0.65"/>
    </linearGradient>
  </defs>

  <!-- Rounded dark editorial tile -->
  <rect x="24" y="24" width="464" height="464" rx="108" fill="url(#glow)"/>
  <rect x="29" y="29" width="454" height="454" rx="103" stroke="url(#borderGrad)" stroke-width="10"/>

  <!-- Crisp ivory downstroke split cleanly at center so background gradient shows through -->
  <path d="M138 136L202 201" stroke="#ECEAE4" stroke-width="56" stroke-linecap="round"/>
  <path d="M310 311L374 376" stroke="#ECEAE4" stroke-width="56" stroke-linecap="round"/>

  <!-- Ascending terracotta-to-gold diagonal upscale arrow forming the second stroke of X -->
  <path d="M144 372L364 148" stroke="url(#accent)" stroke-width="56" stroke-linecap="round"/>
  <path d="M286 130H382V226" stroke="url(#accent)" stroke-width="40" stroke-linecap="round" stroke-linejoin="round"/>
</svg>`;

function buildIcoBuffer(entries) {
  const count = entries.length;
  const headerSize = 6 + count * 16;
  const header = Buffer.alloc(headerSize);
  header.writeUInt16LE(0, 0); // reserved
  header.writeUInt16LE(1, 2); // type 1 = icon
  header.writeUInt16LE(count, 4);

  let offset = headerSize;
  entries.forEach((entry, idx) => {
    const pos = 6 + idx * 16;
    header[pos] = entry.size >= 256 ? 0 : entry.size;
    header[pos + 1] = entry.size >= 256 ? 0 : entry.size;
    header[pos + 2] = 0; // palette count
    header[pos + 3] = 0; // reserved
    header.writeUInt16LE(1, pos + 4); // color planes
    header.writeUInt16LE(32, pos + 6); // bpp
    header.writeUInt32LE(entry.png.length, pos + 8);
    header.writeUInt32LE(offset, pos + 12);
    offset += entry.png.length;
  });

  return Buffer.concat([header, ...entries.map((e) => e.png)]);
}

async function main() {
  fs.mkdirSync(BUILD_DIR, { recursive: true });
  const svgBuf = Buffer.from(SVG, 'utf8');

  const png512 = await sharp(svgBuf).resize(512, 512).png({ compressionLevel: 9 }).toBuffer();
  const iconPngPath = path.join(BUILD_DIR, 'icon.png');
  fs.writeFileSync(iconPngPath, png512);

  const entries = [];
  for (const size of SIZES) {
    const png = await sharp(svgBuf).resize(size, size).png({ compressionLevel: 9 }).toBuffer();
    entries.push({ size, png });
  }
  const icoBuf = buildIcoBuffer(entries);
  const iconIcoPath = path.join(BUILD_DIR, 'icon.ico');
  fs.writeFileSync(iconIcoPath, icoBuf);

  console.log(`Generated ${iconPngPath} (${png512.length} bytes)`);
  console.log(`Generated ${iconIcoPath} (${icoBuf.length} bytes, ${SIZES.join('/')}px)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
