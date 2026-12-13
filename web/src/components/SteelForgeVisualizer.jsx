import { useEffect, useRef } from 'react'

/**
 * Ambient forged-steel strip & thermal micro-crack optical scanner.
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

    // Pre-generate deterministic jagged crack path (normalized 0..1)
    const crackPts = [
      [0.18, 0.56],
      [0.27, 0.51],
      [0.34, 0.58],
      [0.43, 0.48],
      [0.51, 0.53],
      [0.61, 0.44],
      [0.71, 0.49],
      [0.82, 0.41],
    ]
    const branchPts = [
      [0.43, 0.48],
      [0.47, 0.37],
      [0.54, 0.33],
    ]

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

      // 1. Subtle moving brushed hot-rolled steel grain
      const drift = (t * 28) % 64
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.045)'
      ctx.lineWidth = 1
      for (let y = 18; y < h - 18; y += 9) {
        ctx.beginPath()
        ctx.moveTo(0, y)
        ctx.lineTo(w, y)
        ctx.stroke()
      }

      // Vertical rolling-mill calibration ticks drifting slowly
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.05)'
      for (let x = -drift; x < w; x += 64) {
        ctx.beginPath()
        ctx.moveTo(x, h * 0.22)
        ctx.lineTo(x, h * 0.78)
        ctx.stroke()
      }

      // 2. Optical laser scan position (sweeps left -> right)
      const scanNorm = (Math.sin(t * 0.85) + 1) * 0.5
      const scanX = w * (0.12 + scanNorm * 0.76)

      // 3. Forged steel crack (ember glow intensifies as laser passes over it)
      const drawPolyline = (pts, baseWidth, glowAlpha) => {
        ctx.beginPath()
        pts.forEach(([nx, ny], idx) => {
          const px = nx * w
          const py = ny * h
          if (idx === 0) ctx.moveTo(px, py)
          else ctx.lineTo(px, py)
        })
        ctx.strokeStyle = `rgba(224, 122, 34, ${glowAlpha})`
        ctx.lineWidth = baseWidth + 5
        ctx.lineCap = 'round'
        ctx.lineJoin = 'round'
        ctx.stroke()

        ctx.strokeStyle = 'rgba(248, 180, 108, 0.88)'
        ctx.lineWidth = baseWidth
        ctx.stroke()
      }

      const emberPulse = 0.22 + 0.14 * Math.sin(t * 2.2)
      drawPolyline(crackPts, 1.8, emberPulse)
      drawPolyline(branchPts, 1.2, emberPulse * 0.8)

      // Highlight fracture nodes when near laser beam
      crackPts.forEach(([nx, ny]) => {
        const px = nx * w
        const py = ny * h
        const dist = Math.abs(px - scanX)
        if (dist < 42) {
          const intensity = 1 - dist / 42
          ctx.fillStyle = `rgba(242, 140, 51, ${intensity * 0.75})`
          ctx.beginPath()
          ctx.arc(px, py, 3 + intensity * 3, 0, Math.PI * 2)
          ctx.fill()
        }
      })

      // 4. Molten-amber optical laser beam + soft trail
      const beamGrad = ctx.createLinearGradient(scanX - 48, 0, scanX + 14, 0)
      beamGrad.addColorStop(0, 'rgba(224, 122, 34, 0)')
      beamGrad.addColorStop(0.82, 'rgba(224, 122, 34, 0.14)')
      beamGrad.addColorStop(1, 'rgba(224, 122, 34, 0)')
      ctx.fillStyle = beamGrad
      ctx.fillRect(scanX - 48, h * 0.14, 62, h * 0.72)

      ctx.strokeStyle = 'rgba(242, 140, 51, 0.85)'
      ctx.lineWidth = 1.6
      ctx.beginPath()
      ctx.moveTo(scanX, h * 0.14)
      ctx.lineTo(scanX, h * 0.86)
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
        maskImage: 'radial-gradient(ellipse 80% 74% at 50% 50%, black 45%, transparent 100%)',
        WebkitMaskImage: 'radial-gradient(ellipse 80% 74% at 50% 50%, black 45%, transparent 100%)',
      }}
      aria-hidden="true"
    >
      <canvas ref={canvasRef} className="h-full w-full" />
    </div>
  )
}
