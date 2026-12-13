import { useEffect, useRef } from 'react'

function makeRng(seed) {
  let s = seed >>> 0
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0
    return s / 4294967296
  }
}

function subdivideCrack(x1, y1, x2, y2, displace, depth, rng, out) {
  if (depth === 0) {
    out.push([x1, y1, x2, y2])
    return
  }
  const mx = (x1 + x2) * 0.5 + (rng() - 0.5) * displace
  const my = (y1 + y2) * 0.5 + (rng() - 0.5) * displace
  subdivideCrack(x1, y1, mx, my, displace * 0.53, depth - 1, rng, out)
  subdivideCrack(mx, my, x2, y2, displace * 0.53, depth - 1, rng, out)
}

function buildFractureNetwork() {
  const rng = makeRng(202614)
  const paths = []

  // Primary jagged stress fracture positioned cleanly in upper-middle stage
  const mainSegs = []
  subdivideCrack(0.14, 0.44, 0.50, 0.36, 0.065, 5, rng, mainSegs)
  subdivideCrack(0.50, 0.36, 0.86, 0.31, 0.060, 5, rng, mainSegs)
  paths.push({ segs: mainSegs, weight: 1.0 })

  const branches = [
    [0.31, 0.40, 0.22, 0.23, 0.04, 4, 0.65],
    [0.47, 0.36, 0.56, 0.18, 0.042, 4, 0.70],
    [0.54, 0.35, 0.64, 0.53, 0.042, 4, 0.66],
    [0.70, 0.33, 0.79, 0.21, 0.032, 3, 0.44],
    [0.39, 0.39, 0.45, 0.52, 0.034, 3, 0.46],
    [0.52, 0.25, 0.47, 0.16, 0.022, 3, 0.32],
    [0.60, 0.45, 0.70, 0.50, 0.022, 3, 0.30],
  ]

  for (const [x1, y1, x2, y2, disp, depth, weight] of branches) {
    const segs = []
    subdivideCrack(x1, y1, x2, y2, disp, depth, rng, segs)
    paths.push({ segs, weight })
  }
  return paths
}

function createSteelPlateCanvas() {
  const off = document.createElement('canvas')
  off.width = 256
  off.height = 256
  const octx = off.getContext('2d')
  if (!octx) return off

  const rng = makeRng(7731)
  const imgData = octx.createImageData(256, 256)
  const d = imgData.data
  // Anisotropic horizontal hot-rolled grain + mill-scale micro-pits
  for (let y = 0; y < 256; y++) {
    const rowBias = (rng() - 0.5) * 14
    for (let x = 0; x < 256; x++) {
      const idx = (y * 256 + x) * 4
      const fine = (rng() - 0.5) * 18
      const base = 24 + rowBias + fine
      d[idx] = Math.max(8, Math.min(48, base))
      d[idx + 1] = Math.max(10, Math.min(54, base + 4))
      d[idx + 2] = Math.max(14, Math.min(64, base + 10))
      d[idx + 3] = 255
    }
  }
  octx.putImageData(imgData, 0, 0)

  // Subtle horizontal rolling streaks
  for (let i = 0; i < 65; i++) {
    const y = rng() * 256
    octx.strokeStyle = `rgba(148, 163, 184, ${0.03 + rng() * 0.05})`
    octx.lineWidth = 0.7 + rng() * 0.8
    octx.beginPath()
    octx.moveTo(0, y)
    octx.lineTo(256, y)
    octx.stroke()
  }
  return off
}

const FRACTURE_NETWORK = buildFractureNetwork()

/**
 * Photorealistic forged-steel surface, 3D-beveled molten fracture, rising micro-sparks,
 * and optical laser scanner blending into the #12171F foundry panel.
 */
export function SteelForgeVisualizer() {
  const canvasRef = useRef(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const steelTex = createSteelPlateCanvas()
    const sparkRng = makeRng(4419)
    const sparks = []
    let animId = 0
    let t = 0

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

      // 1. Procedural hot-rolled steel texture + slow metallic sheen
      const pattern = ctx.createPattern(steelTex, 'repeat')
      if (pattern) {
        ctx.save()
        ctx.globalAlpha = 0.55
        ctx.translate(-((t * 14) % 256), 0)
        ctx.fillStyle = pattern
        ctx.fillRect((t * 14) % 256, 0, w + 256, h)
        ctx.restore()
      }

      const scanNorm = (Math.sin(t * 0.8) + 1) * 0.5
      const scanX = w * (0.14 + scanNorm * 0.72)

      // Specular metallic reflection following the optical laser
      const sheen = ctx.createRadialGradient(scanX, h * 0.37, 8, scanX, h * 0.37, w * 0.36)
      sheen.addColorStop(0, 'rgba(224, 122, 34, 0.10)')
      sheen.addColorStop(0.35, 'rgba(148, 163, 184, 0.06)')
      sheen.addColorStop(1, 'rgba(18, 23, 31, 0)')
      ctx.fillStyle = sheen
      ctx.fillRect(0, 0, w, h)

      // 2. 3D-Beveled Fractal Fracture (Specular Lip -> HAZ Bloom -> Carved Shadow -> Molten Core)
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

          const midRatio = 1 - Math.abs(i / n - 0.45) * 0.72
          const segWidth = Math.max(0.5, 2.7 * weight * midRatio)

          const cx = (x1 + x2) * 0.5
          const cy = (y1 + y2) * 0.5
          const dist = Math.abs(cx - scanX)
          const heat = Math.max(0, 1 - dist / (w * 0.14))
          const pulse = 0.34 + 0.14 * Math.sin(t * 2.6 + nx1 * 10)

          // Spawn tiny rising micro-sparks when laser hits primary crack
          if (!reducedMotion && weight > 0.8 && heat > 0.78 && sparks.length < 22 && sparkRng() < 0.08) {
            sparks.push({
              x: cx,
              y: cy,
              vx: (sparkRng() - 0.5) * 0.9,
              vy: -(0.6 + sparkRng() * 1.3),
              life: 1.0,
              size: 0.9 + sparkRng() * 1.4,
            })
          }

          // Top-left metallic catch-light lip (makes fissure look physically split open)
          ctx.strokeStyle = `rgba(148, 163, 184, ${(0.18 + heat * 0.18) * weight})`
          ctx.lineWidth = segWidth + 0.6
          ctx.beginPath()
          ctx.moveTo(x1 - 0.8, y1 - 1.0)
          ctx.lineTo(x2 - 0.8, y2 - 1.0)
          ctx.stroke()

          // Heat-affected zone amber bloom
          ctx.strokeStyle = `rgba(224, 122, 34, ${(pulse * 0.36 + heat * 0.42) * weight})`
          ctx.lineWidth = segWidth + 7 + heat * 5
          ctx.beginPath()
          ctx.moveTo(x1, y1)
          ctx.lineTo(x2, y2)
          ctx.stroke()

          // Deep carved steel cavity
          ctx.strokeStyle = 'rgba(3, 5, 8, 0.95)'
          ctx.lineWidth = segWidth + 1.5
          ctx.beginPath()
          ctx.moveTo(x1 + 0.7, y1 + 1.1)
          ctx.lineTo(x2 + 0.7, y2 + 1.1)
          ctx.stroke()

          // Molten white-hot core
          const r = 242 + Math.round(heat * 13)
          const g = 128 + Math.round(heat * 108)
          const b = 38 + Math.round(heat * 165)
          ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${0.58 + heat * 0.42})`
          ctx.lineWidth = Math.max(0.45, segWidth * 0.62)
          ctx.beginPath()
          ctx.moveTo(x1, y1)
          ctx.lineTo(x2, y2)
          ctx.stroke()
        }
      }

      // 3. Update & draw rising micro-embers
      for (let i = sparks.length - 1; i >= 0; i--) {
        const sp = sparks[i]
        sp.x += sp.vx
        sp.y += sp.vy
        sp.vy += 0.025
        sp.life -= 0.026
        if (sp.life <= 0) {
          sparks.splice(i, 1)
          continue
        }
        ctx.fillStyle = `rgba(255, ${160 + Math.round(sp.life * 80)}, 80, ${sp.life * 0.9})`
        ctx.beginPath()
        ctx.arc(sp.x, sp.y, sp.size * sp.life, 0, Math.PI * 2)
        ctx.fill()
      }

      // 4. Optical laser scan beam + live coordinate HUD
      const beamGrad = ctx.createLinearGradient(scanX - 58, 0, scanX + 18, 0)
      beamGrad.addColorStop(0, 'rgba(224, 122, 34, 0)')
      beamGrad.addColorStop(0.8, 'rgba(224, 122, 34, 0.16)')
      beamGrad.addColorStop(1, 'rgba(224, 122, 34, 0)')
      ctx.fillStyle = beamGrad
      ctx.fillRect(scanX - 58, h * 0.09, 76, h * 0.56)

      ctx.strokeStyle = 'rgba(255, 194, 118, 0.92)'
      ctx.lineWidth = 1.4
      ctx.beginPath()
      ctx.moveTo(scanX, h * 0.09)
      ctx.lineTo(scanX, h * 0.65)
      ctx.stroke()

      // Live X-mm coordinate tag following laser
      ctx.font = '600 10px "JetBrains Mono", monospace'
      ctx.fillStyle = 'rgba(248, 174, 96, 0.8)'
      const mmX = Math.round(scanNorm * 200)
      ctx.fillText(`X:${String(mmX).padStart(3, '0')}mm`, Math.min(w - 64, scanX + 6), h * 0.12)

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
        maskImage: 'radial-gradient(ellipse 88% 82% at 50% 42%, black 48%, transparent 100%)',
        WebkitMaskImage: 'radial-gradient(ellipse 88% 82% at 50% 42%, black 48%, transparent 100%)',
      }}
      aria-hidden="true"
    >
      <canvas ref={canvasRef} className="h-full w-full" />
    </div>
  )
}
