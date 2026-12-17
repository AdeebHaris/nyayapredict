/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        app: {
          bg: '#080a0f',
          panel: '#111520',
          subtle: '#0a0d14',
          input: '#0a0d14',
          hover: '#181e2e',
        },
        border: {
          DEFAULT: '#1f2738',
          muted: '#161c28',
          focus: '#38bdf8',
        },
        brand: {
          blue: '#38bdf8',
          'blue-hover': '#0ea5e9',
          'blue-light': '#93c5fd',
          'blue-dark': '#0284c7',
        },
        text: {
          main: '#cbd5e1',
          heading: '#e2e8f0',
          muted: '#8896ab',
          dim: '#556275',
        },
      },
      fontFamily: {
        sans: ['Plus Jakarta Sans', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
    },
  },
  plugins: [],
}
