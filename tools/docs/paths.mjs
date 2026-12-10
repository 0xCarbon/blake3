// SPDX-License-Identifier: Apache-2.0 OR MIT
const segments = (process.env.DOCS_BASE || '/').split('/').filter(Boolean);
export const publicationBase = segments.length ? `/${segments.join('/')}/` : '/';
