// SPDX-License-Identifier: Apache-2.0 OR MIT
import { ExpressiveCodeTheme } from '@astrojs/starlight/expressive-code';

// Dark and light syntax themes tuned so every token clears WCAG AA against its
// code background. Values mirror the --code-* tokens in tools/docs/shared.css.
const palette = {
  dark: {
    bg: '#141917',
    fg: '#e3e6df',
    muted: '#8d9792',
    comment: '#8b958f',
    keyword: '#c6b3ff',
    fn: '#f2c55c',
    string: '#93dbb4',
    number: '#ff9fc6',
    type: '#f4ad85',
    punct: '#a3aca6',
  },
  light: {
    bg: '#f6f5f0',
    fg: '#1d2420',
    muted: '#5b645f',
    comment: '#626b66',
    keyword: '#5a33ad',
    fn: '#875200',
    string: '#13693f',
    number: '#ac2860',
    type: '#9e4219',
    punct: '#56605a',
  },
};

function theme(name, type) {
  const c = palette[type];
  const rule = (scope, foreground, fontStyle) => ({
    scope,
    settings: fontStyle ? { foreground, fontStyle } : { foreground },
  });
  return {
    name,
    type,
    colors: {
      'editor.background': c.bg,
      'editor.foreground': c.fg,
      'terminal.background': c.bg,
      'terminal.foreground': c.fg,
    },
    tokenColors: [
      { settings: { foreground: c.fg, background: c.bg } },
      rule(['comment', 'punctuation.definition.comment'], c.comment, 'italic'),
      rule(
        [
          'keyword',
          'keyword.control',
          'keyword.other',
          'storage.modifier',
          'constant.language',
          'variable.language',
        ],
        c.keyword,
      ),
      rule(
        ['keyword.operator', 'punctuation', 'meta.brace', 'punctuation.separator', 'punctuation.terminator'],
        c.punct,
      ),
      rule(['entity.name.function', 'support.function', 'meta.function-call.generic', 'variable.function'], c.fn),
      rule(['string', 'string.quoted', 'punctuation.definition.string', 'string.template'], c.string),
      rule(['constant.numeric', 'constant.character.escape', 'constant.other'], c.number),
      rule(
        ['storage.type', 'entity.name.type', 'support.type', 'support.class', 'entity.name.class'],
        c.type,
      ),
      rule(
        [
          'entity.name.package',
          'entity.name.import',
          'variable.other.object',
          'variable.other.readwrite',
          'variable',
          'meta.definition.variable',
        ],
        c.fg,
      ),
      rule(['variable.parameter', 'variable.other.constant', 'text.variable', 'punctuation.definition.variable'], c.number),
      rule(['entity.name.tag', 'support.function.builtin.shell', 'entity.name.command'], c.fn),
      rule(['markup.heading', 'markup.bold'], c.keyword, 'bold'),
      rule(['markup.italic'], c.fg, 'italic'),
    ],
  };
}

export const expressiveCode = {
  themes: [
    new ExpressiveCodeTheme(theme('carbon-dark', 'dark')),
    new ExpressiveCodeTheme(theme('carbon-light', 'light')),
  ],
  useStarlightUiThemeColors: false,
  styleOverrides: {
    borderRadius: '0.75rem',
    borderColor: 'var(--doc-code-border)',
    codeBackground: 'var(--doc-code-bg)',
    codeFontFamily: 'var(--__sl-font-mono)',
    codeFontSize: '0.875rem',
    codeLineHeight: '1.7',
    codePaddingBlock: '1.05rem',
    codePaddingInline: '1.25rem',
    uiFontFamily: 'var(--__sl-font)',
    scrollbarThumbColor: 'var(--doc-code-scroll)',
    scrollbarThumbHoverColor: 'var(--doc-code-scroll-hover)',
    focusBorder: 'var(--sl-color-accent)',
    frames: {
      editorBackground: 'var(--doc-code-bg)',
      terminalBackground: 'var(--doc-code-bg)',
      editorActiveTabBackground: 'var(--doc-code-bg)',
      editorActiveTabForeground: 'var(--sl-color-white)',
      editorActiveTabIndicatorTopColor: 'var(--sl-color-accent)',
      editorActiveTabIndicatorBottomColor: 'transparent',
      editorTabBarBackground: 'var(--doc-code-chrome)',
      editorTabBarBorderBottomColor: 'var(--doc-code-border)',
      editorTabBorderRadius: '0',
      terminalTitlebarBackground: 'var(--doc-code-chrome)',
      terminalTitlebarForeground: 'var(--sl-color-gray-3)',
      terminalTitlebarBorderBottomColor: 'var(--doc-code-border)',
      terminalTitlebarDotsForeground: 'var(--doc-code-dots)',
      terminalTitlebarDotsOpacity: '1',
      inlineButtonForeground: 'var(--sl-color-gray-2)',
      inlineButtonBackground: 'var(--sl-color-gray-5)',
      inlineButtonBorder: 'var(--doc-code-border)',
      tooltipSuccessBackground: 'var(--sl-color-accent)',
      tooltipSuccessForeground: 'var(--sl-color-black)',
      frameBoxShadowCssValue: 'none',
      shadowColor: 'transparent',
    },
    textMarkers: {
      markBackground: 'var(--doc-code-mark)',
      markBorderColor: 'var(--sl-color-accent)',
    },
  },
};
