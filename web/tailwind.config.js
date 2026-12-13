/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        foundry: {
          bg: '#0B0E13',
          surface: '#12171F',
          elevated: '#181F2A',
          border: '#252F3D',
          text: '#F0F4F8',
          muted: '#8B98A9',
        },
        ambercore: {
          DEFAULT: '#E07A22',
          hover: '#F28C33',
          soft: 'rgba(224, 122, 34, 0.14)',
        },
      },
      fontFamily: {
        display: ['"Space Grotesk"', 'system-ui', 'sans-serif'],
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
}
