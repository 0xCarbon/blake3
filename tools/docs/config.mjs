// SPDX-License-Identifier: Apache-2.0 OR MIT
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { publicationBase } from './paths.mjs';

const repoUrl = 'https://github.com/0xCarbon/blake3';

export function documentation() {
  return defineConfig({
    site: process.env.DOCS_SITE,
    base: publicationBase,
    trailingSlash: 'always',
    integrations: [
      starlight({
        title: 'blake3',
        description:
          'High-performance pure-Go BLAKE3 hashing, Bao verified streaming, and LtHash homomorphic multiset hashing (Go >= 1.27.5, CGO_ENABLED=0, simd/archsimd).',
        favicon: '/favicon.svg',
        logo: { src: './src/assets/mark.svg', alt: '' },
        head: [
          { tag: 'meta', attrs: { name: 'theme-color', content: '#0e3b2b' } },
        ],
        customCss: [
          '@fontsource-variable/inter/opsz.css',
          '@fontsource-variable/inter/opsz-italic.css',
          '@fontsource-variable/fraunces/opsz.css',
          '@fontsource-variable/fraunces/opsz-italic.css',
          '@fontsource-variable/jetbrains-mono/wght.css',
          '../tools/docs/shared.css',
          './src/styles/brand.css',
        ],
        social: [{ icon: 'github', label: 'GitHub', href: repoUrl }],
        editLink: { baseUrl: `${repoUrl}/edit/main/docs/` },
        sidebar: [
          { label: 'Overview', slug: 'index' },
          {
            label: 'Start here',
            items: ['getting-started', 'architecture'],
          },
          {
            label: 'Guides',
            items: ['guides/blake3', 'guides/bao', 'guides/lthash'],
          },
          {
            label: 'Engineering',
            items: ['engineering/contributing', 'engineering/security'],
          },
        ],
      }),
    ],
  });
}
