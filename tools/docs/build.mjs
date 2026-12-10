// SPDX-License-Identifier: Apache-2.0 OR MIT
import { cp, mkdir, rm } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const root = new URL('../../', import.meta.url);
const output = new URL('dist/site/', root);
await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });
await cp(new URL('docs/dist/', root), output, { recursive: true });
console.log(`Documentation site assembled at ${fileURLToPath(output)}`);
