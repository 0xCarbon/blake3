// SPDX-License-Identifier: Apache-2.0 OR MIT
import { readdir, readFile, stat } from 'node:fs/promises';
import { resolve, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { publicationBase } from './paths.mjs';

const root = fileURLToPath(new URL('../../dist/site/', import.meta.url));

async function files(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  return (
    await Promise.all(
      entries.map((entry) =>
        entry.isDirectory() ? files(resolve(directory, entry.name)) : [resolve(directory, entry.name)],
      ),
    )
  ).flat();
}

const pages = (await files(root)).filter((file) => file.endsWith('.html'));
const documents = new Map(await Promise.all(pages.map(async (file) => [file, await readFile(file, 'utf8')])));
const errors = [];
let links = 0;

const decode = (value) =>
  value
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)));

for (const [file, html] of documents) {
  const page = relative(root, file).split(sep).join('/');
  const origin = new URL(`${publicationBase}${page}`, 'https://docs.invalid');
  if (!/<title>[^<]+<\/title>/.test(html)) errors.push(`${page}: missing title`);
  if (!/<html[^>]+lang="en"/.test(html)) errors.push(`${page}: missing English language metadata`);

  for (const match of html.matchAll(/\b(?:href|src)="([^"]+)"/g)) {
    const url = new URL(decode(match[1]), origin);
    if (url.origin !== origin.origin) continue;
    if (!url.pathname.startsWith(publicationBase)) {
      errors.push(`${page}: link escapes publication base: ${url.pathname}`);
      continue;
    }
    const pathname = decodeURIComponent(url.pathname.slice(publicationBase.length));
    let target = resolve(root, pathname);
    if (relative(root, target).startsWith('..')) {
      errors.push(`${page}: escaped output path`);
      continue;
    }
    try {
      if ((await stat(target)).isDirectory()) target = resolve(target, 'index.html');
      await stat(target);
    } catch {
      errors.push(`${page}: missing ${match[1]}`);
      continue;
    }
    links++;
    if (url.hash && documents.has(target)) {
      const id = decodeURIComponent(url.hash.slice(1));
      const ids = new Set([...documents.get(target).matchAll(/\bid="([^"]+)"/g)].map((item) => decode(item[1])));
      if (!ids.has(id)) errors.push(`${page}: missing fragment ${match[1]}`);
    }
  }
}

const requiredArtifacts = [
  'index.html',
  'getting-started/index.html',
  'architecture/index.html',
  'guides/blake3/index.html',
  'guides/bao/index.html',
  'guides/lthash/index.html',
  'engineering/contributing/index.html',
  'engineering/security/index.html',
  '404.html',
  'pagefind/pagefind.js',
];

for (const artifact of requiredArtifacts) {
  try {
    await stat(resolve(root, artifact));
  } catch {
    errors.push(`Missing required site artifact: ${artifact}`);
  }
}

if (errors.length) {
  console.error([...new Set(errors)].join('\n'));
  process.exitCode = 1;
} else {
  console.log(`Checked ${pages.length} pages and ${links} local links/assets at ${publicationBase}; Pagefind index present.`);
}
