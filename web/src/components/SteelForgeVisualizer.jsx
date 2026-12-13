import { useEffect, useRef } from 'react'

/**
 * Generates an organic fractal crack segment via midpoint displacement.
 */
function subdivideCrack(x1, y1, x2, y2, displace, depth, rng, out) {
  if (depth === 0) {
    out.push([x1, y1, x2, y2])
    return
  }
  const mx = (x1 + x2) * 0.5 + (rng() - 0.5) * displace
  const my = (y1 + y2) * 0.5 + (rng() - 0.5) * displace
  subdivideCrack(x1, y1, mx, my, displace * 0.54, depth - 1, rng, out)
  subdivideCrack(mx, my, x2, y2, displace * 0.54, depth - 1, rng, out)
}

function makeRng(seed) {
  let s = seed >>> 0
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0
    return s / 4294967296
  }
}

function buildFractureNetwork() {
  const rng = makeRng(202612)
  const paths = []

  // Primary stress fissure (tapered from center outward)
  const mainSegs = []
  subdivideCrack(0.16, 0.58, 0.50, 0.49, 0.08, 5, rng, mainSegs)
  subdivideCrack(0.50, 0.49, 0.84, 0.42, 0.075, 5, rng, mainSegs)
  paths.push({ segs: mainSegs, weight: 1.0 })

  // Secondary branching fractures
  const branches = [
    [0.34, 0.53, 0.25, 0.36, 0.045, 4, 0.65],
    [0.48, 0.49, 0.57, 0.30, 0.05, 4, 0.72],
    [0.54, 0.48, 0.63, 0.68, 0.05, 4, 0.68],
    [0.69, 0.45, 0.77, 0.32, 0.035, 3, 0.45],
    [0.39, 0.52, 0.44, 0.67, 0.04, 3, 0.48],
    // Tertiary hairline micro-fissures
    [0.53, 0.38, 0.49, 0.28, 0.025, 3, 0.32],
    [0.59, 0.59, 0.68, 0.65, 0.025, 3, 0.30],
  ]

  for (const [x1, y1, x2, y2, disp, depth, weight] of branches) {
    const segs = []
    subdivideCrack(x1, y1, x2, y2, disp, depth, rng, segs)
    paths.push({ segs, weight })
  }

  return paths
}

const FRACTURE_NETWORK = buildFractureNetwork()

/**
 * Photorealistic forged-steel surface & fractal molten fracture scanner.
 * Blends seamlessly into the #12171F foundry panel via radial edge masking.
 */
export function SteelForgeVisualizer() {
  const canvasRef = useRef(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let animId = 0
    let t = 0

    // Pre-seed subtle steel grain lines
    const grainRng = makeRng(991)
    const grainLines = Array.from({ length: 48 }, () => ({
      y: 0.14 + grainRng() * 0.72,
      alpha: 0.025 + grainRng() * 0.04,
      len: 0.35 + grainRng() * 0.55,
      xOff: grainRng(),
    }))

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const rect = canvas.getBoundingClientRect()
      canvas.width = Math.max(1, Math.floor(rect.width * dpr))
      canvas.height = Math.max(1, Math.floor(rect.height * dpr))
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    }

    resize()
    window.addEventListener('resize', resize)

    function draw() {
      const w = canvas.clientWidth
      const h = canvas.clientHeight
      if (!w || !h) return

      ctx.clearRect(0, 0, w, h)

      // 1. Subtle brushed hot-rolled steel grain + metallic sheen
      const sheenX = w * ((Math.sin(t * 0.55) + 1) * 0.5)
      const sheen = ctx.createRadialGradient(sheenX, h * 0.5, 10, sheenX, h * 0.5, w * 0.45)
      sheen.addColorStop(0, 'rgba(148, 163, 184, 0.075)')
      sheen.addColorStop(1, 'rgba(18, 23, 31, 0)')
      ctx.fillStyle = sheen
      ctx.fillRect(0, 0, w, h)

      ctx.lineWidth = 1
      for (const g of grainLines) {
        const y = g.y * h
        const startX = ((g.xOff + t * 0.03) % 1) * w - w * 0.2
        ctx.strokeStyle = `rgba(148, 163, 184, ${g.alpha})`
        ctx.beginPath()
        ctx.moveTo(startX, y)
        ctx.lineTo(startX + g.len * w, y)
        ctx.stroke()
      }

      // 2. Optical laser scan position (sweeps smoothly left <-> right)
      const scanNorm = (Math.sin(t * 0.85) + 1) * 0.5
      const scanX = w * (0.14 + scanNorm * 0.72)

      // 3. Render 3-layer physical fractal fracture (HAZ glow -> carved shadow -> molten core)
      ctx.lineCap = 'round'
      ctx.lineJoin = 'round'

      for (const { segs, weight } of FRACTURE_NETWORK) {
        const n = segs.length
        for (let i = 0; i < n; i++) {
          const [nx1, ny1, nx2, ny2] = segs[i]
          const x1 = nx1 * w
          const y1 = ny1 * h
          const x2 = nx2 * w
          const y2 = ny2 * h

          // Taper toward tips
          const midRatio = 1 - Math.abs((i / n) - 0.45) * 0.75
          const segWidth = Math.max(0.45, 2.5 * weight * midRatio)

          // Proximity to optical laser ignites the crack
          const cx = (x1 + x2) * 0.5
          const dist = Math.abs(cx - scanX)
          const heat = Math.max(0, 1 - dist / (w * 0.16))
          const pulse = 0.32 + 0.12 * Math.sin(t * 2.4 + nx1 * 8)

          // Layer A: Thermal heat-affected zone bloom
          ctx.strokeStyle = `rgba(224, 122, 34, ${(pulse * 0.38 + heat * 0.36) * weight})`
          ctx.lineWidth = segWidth + 6 + heat * 4
          ctx.beginPath()
          ctx.moveTo(x1, y1)
          ctx.lineTo(x2, y2)
          ctx.stroke()

          // Layer B: Recessed dark steel fissure bevel (physical depth)
          ctx.strokeStyle = 'rgba(4, 6, 10, 0.92)'
          ctx.lineWidth = segWidth + 1.4
          ctx.beginPath()
          ctx.moveTo(x1 + 0.8, y1 + 1.1)
          ctx.lineTo(x2 + 0.8, y2 + 1.1)
          ctx.stroke()

          // Layer C: Glowing molten inner seam (white-hot under laser)
          const r = 240 + Math.round(heat * 15)
          const g = 135 + Math.round(heat * 95)
          const b = 45 + Math.round(heat * 130)
          ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${0.55 + heat * 0.45})`
          ctx.lineWidth = Math.max(0.4, segWidth * 0.65)
          ctx.beginPath()
          ctx.moveTo(x1, y1)
          ctx.lineTo(x2, y2)
          ctx.stroke()
        }
      }

      // 4. Molten-amber optical laser beam + soft inspection trail
      const beamGrad = ctx.createLinearGradient(scanX - 54, 0, scanX + 18, 0)
      beamGrad.addColorStop(0, 'rgba(224, 122, 34, 0)')
      beamGrad.addColorStop(0.78, 'rgba(224, 122, 34, 0.13)')
      beamGrad.addColorStop(1, 'rgba(224, 122, 34, 0)')
      ctx.fillStyle = beamGrad
      ctx.fillRect(scanX - 54, h * 0.12, 72, h * 0.76)

      ctx.strokeStyle = 'rgba(248, 174, 96, 0.88)'
      ctx.lineWidth = 1.4
      ctx.beginPath()
      ctx.moveTo(scanX, h * 0.12)
      ctx.lineTo(scanX, h * 0.88)
      ctx.stroke()

      if (!reducedMotion) {
        t += 0.016
        animId = requestAnimationFrame(draw)
      }
    }

    draw()
    return () => {
      cancelAnimationFrame(animId)
      window.removeEventListener('resize', resize)
    }
  }, [])

  return (
    <div
      className="pointer-events-none absolute inset-0 overflow-hidden rounded-lg"
      style={{
        maskImage: 'radial-gradient(ellipse 84% 78% at 50% 50%, black 42%, transparent 100%)',
        WebkitMaskImage: 'radial-gradient(ellipse 84% 78% at 50% 50%, black 42%, transparent 100%)',
      }}
      aria-hidden="true"
    >
      <canvas ref={canvasRef} className="h-full w-full" />
    </div>
  )
}
