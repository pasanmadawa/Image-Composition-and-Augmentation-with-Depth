import { useEffect, useRef, useState } from 'react'

const REAL_SIZE_PRIORS = {
  person: { height: 1.7, width: 0.55, depth: 0.35 },
  chair: { height: 1.0, width: 0.65, depth: 0.7 },
  couch: { height: 0.95, width: 2.0, depth: 0.95 },
  bench: { height: 0.95, width: 1.8, depth: 0.75 },
  bed: { height: 0.65, width: 2.0, depth: 2.0 },
  bicycle: { height: 1.1, width: 1.7, depth: 0.55 },
  motorcycle: { height: 1.2, width: 2.1, depth: 0.85 },
  car: { height: 1.5, width: 4.3, depth: 1.8 },
  truck: { height: 3.2, width: 7.0, depth: 2.6 },
  bus: { height: 3.2, width: 10.0, depth: 2.6 },
  boat: { height: 2.5, width: 6.0, depth: 2.0 },
  umbrella: { height: 1.9, width: 1.8, depth: 1.8 },
  'potted plant': { height: 1.4, width: 0.8, depth: 0.8 },
  plant: { height: 1.4, width: 0.8, depth: 0.8 },
  'dining table': { height: 0.75, width: 1.2, depth: 0.8 },
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max)
}

function normalizeLabel(labelName) {
  return String(labelName ?? '')
    .toLowerCase()
    .replace(/[_-]+/g, ' ')
    .trim()
}

function getRealSizePrior(labelName) {
  const normalized = normalizeLabel(labelName)
  if (!normalized || normalized.startsWith('cluster-')) {
    return null
  }

  if (REAL_SIZE_PRIORS[normalized]) {
    return REAL_SIZE_PRIORS[normalized]
  }

  return Object.entries(REAL_SIZE_PRIORS).find(([key]) => normalized.includes(key))?.[1] ?? null
}

function sampleDepthStats(depthImage, bbox) {
  if (!depthImage || !bbox) {
    return null
  }

  const canvas = document.createElement('canvas')
  canvas.width = depthImage.width
  canvas.height = depthImage.height
  const context = canvas.getContext('2d', { willReadFrequently: true })
  context.drawImage(depthImage, 0, 0)

  const [rawX1, rawY1, rawX2, rawY2] = bbox
  const x1 = clamp(Math.floor(rawX1), 0, depthImage.width - 1)
  const y1 = clamp(Math.floor(rawY1), 0, depthImage.height - 1)
  const x2 = clamp(Math.floor(rawX2), x1, depthImage.width - 1)
  const y2 = clamp(Math.floor(rawY2), y1, depthImage.height - 1)
  const width = Math.max(1, x2 - x1 + 1)
  const height = Math.max(1, y2 - y1 + 1)
  const imageData = context.getImageData(x1, y1, width, height).data
  if (!imageData.length) {
    return null
  }

  const values = []
  for (let index = 0; index < imageData.length; index += 4) {
    values.push(imageData[index])
  }
  values.sort((left, right) => left - right)
  const median = values[Math.floor(values.length / 2)] / 255

  const topSlice = context.getImageData(0, 0, depthImage.width, Math.max(1, Math.floor(depthImage.height * 0.2))).data
  const bottomSlice = context.getImageData(
    0,
    Math.max(0, Math.floor(depthImage.height * 0.8)),
    depthImage.width,
    Math.max(1, depthImage.height - Math.floor(depthImage.height * 0.8)),
  ).data

  let topMean = 0
  for (let index = 0; index < topSlice.length; index += 4) {
    topMean += topSlice[index]
  }
  topMean /= Math.max(1, topSlice.length / 4)

  let bottomMean = 0
  for (let index = 0; index < bottomSlice.length; index += 4) {
    bottomMean += bottomSlice[index]
  }
  bottomMean /= Math.max(1, bottomSlice.length / 4)

  const largerMeansCloser = bottomMean >= topMean
  const closeness = largerMeansCloser ? median : 1 - median
  return {
    closeness: clamp(closeness, 0, 1),
  }
}

function measureForegroundSubjectBounds(foregroundImage) {
  if (!foregroundImage) {
    return null
  }

  if (foregroundImage.__subjectBounds) {
    return foregroundImage.__subjectBounds
  }

  const canvas = document.createElement('canvas')
  canvas.width = foregroundImage.width
  canvas.height = foregroundImage.height
  const context = canvas.getContext('2d', { willReadFrequently: true })
  context.drawImage(foregroundImage, 0, 0)

  const { data } = context.getImageData(0, 0, foregroundImage.width, foregroundImage.height)
  let minX = foregroundImage.width
  let minY = foregroundImage.height
  let maxX = -1
  let maxY = -1

  for (let index = 3; index < data.length; index += 4) {
    if (data[index] <= 12) {
      continue
    }

    const pixelIndex = (index - 3) / 4
    const x = pixelIndex % foregroundImage.width
    const y = Math.floor(pixelIndex / foregroundImage.width)
    minX = Math.min(minX, x)
    minY = Math.min(minY, y)
    maxX = Math.max(maxX, x)
    maxY = Math.max(maxY, y)
  }

  const fallbackBounds = {
    x: 0,
    y: 0,
    width: foregroundImage.width,
    height: foregroundImage.height,
  }
  const bounds =
    maxX >= minX && maxY >= minY
      ? {
          x: minX,
          y: minY,
          width: maxX - minX + 1,
          height: maxY - minY + 1,
        }
      : fallbackBounds

  foregroundImage.__subjectBounds = bounds
  return bounds
}

function inferForegroundPrior(subjectWidth, subjectHeight) {
  const aspect = subjectHeight / Math.max(1, subjectWidth)
  if (aspect >= 2.15) {
    return REAL_SIZE_PRIORS.person
  }
  if (aspect >= 1.45) {
    return { height: 1.45, width: 0.75, depth: 0.45 }
  }
  if (aspect >= 0.85) {
    return { height: 1.0, width: 1.05, depth: 0.75 }
  }
  return { height: 0.85, width: 1.55, depth: 0.95 }
}

function extractTargetFrame(targetObject) {
  if (!targetObject?.bbox) {
    return null
  }

  const contour = Array.isArray(targetObject.contour) ? targetObject.contour : []
  const contourXs = contour.map(([x]) => x)
  const contourYs = contour.map(([, y]) => y)
  const [bboxX1, bboxY1, bboxX2, bboxY2] = targetObject.bbox
  const x1 = contourXs.length ? Math.min(...contourXs) : bboxX1
  const y1 = contourYs.length ? Math.min(...contourYs) : bboxY1
  const x2 = contourXs.length ? Math.max(...contourXs) : bboxX2
  const y2 = contourYs.length ? Math.max(...contourYs) : bboxY2
  const center = Array.isArray(targetObject.center)
    ? { x: targetObject.center[0], y: targetObject.center[1] }
    : { x: x1 + (x2 - x1 + 1) / 2, y: y1 + (y2 - y1 + 1) / 2 }
  const foot = Array.isArray(targetObject.foot)
    ? { x: targetObject.foot[0], y: targetObject.foot[1] }
    : { x: x1 + (x2 - x1 + 1) / 2, y: y2 }

  return {
    x1,
    y1,
    x2,
    y2,
    center,
    foot,
    width: Math.max(1, x2 - x1 + 1),
    height: Math.max(1, y2 - y1 + 1),
    contour,
  }
}

function estimatePerspectiveSubjectHeight(backgroundImage, frame, subjectPrior, depthStats) {
  const groundRatio = clamp((frame.foot.y + 1) / backgroundImage.height, 0, 1)
  const humanReferenceHeight =
    backgroundImage.height * (0.05 + groundRatio * 0.115) * (0.84 + (depthStats?.closeness ?? 0.5) * 0.2)
  return humanReferenceHeight * (subjectPrior.height / REAL_SIZE_PRIORS.person.height)
}

function estimateTargetRelativeHeight(frame, targetObject, subjectPrior, subjectAspect) {
  const targetPrior = getRealSizePrior(targetObject?.label_name)
  if (!targetPrior) {
    return null
  }

  const heightFromTargetHeight = frame.height * (subjectPrior.height / targetPrior.height)
  const heightFromTargetWidth = frame.width * (subjectPrior.width / targetPrior.width) * subjectAspect
  const depthCompatibility = clamp(targetPrior.depth / Math.max(subjectPrior.depth, 0.1), 0.65, 1.2)
  const weightedHeight = heightFromTargetHeight * 0.62 + heightFromTargetWidth * 0.38
  return weightedHeight * (0.94 + depthCompatibility * 0.06)
}

function constrainPlacementToTarget(candidate, backgroundImage, foregroundImage, targetObject, placementMode) {
  if (!backgroundImage || !foregroundImage) {
    return candidate
  }

  const width = foregroundImage.width * candidate.scale
  const height = foregroundImage.height * candidate.scale
  const maxX = Math.max(0, backgroundImage.width - width)
  const maxY = Math.max(0, backgroundImage.height - height)
  let nextX = clamp(candidate.x, 0, maxX)
  let nextY = clamp(candidate.y, 0, maxY)

  if (placementMode === 'behind' || placementMode === 'inside') {
    const frame = extractTargetFrame(targetObject)
    const subjectBounds = measureForegroundSubjectBounds(foregroundImage)
    if (frame && subjectBounds) {
      const minTargetX = frame.x1 - subjectBounds.x * candidate.scale
      const maxTargetX = frame.x2 + 1 - (subjectBounds.x + subjectBounds.width) * candidate.scale
      const minTargetY = frame.y1 - subjectBounds.y * candidate.scale
      const maxTargetY = frame.y2 + 1 - (subjectBounds.y + subjectBounds.height) * candidate.scale

      if (maxTargetX >= minTargetX) {
        nextX = clamp(nextX, Math.max(0, minTargetX), Math.min(maxX, maxTargetX))
      }
      if (maxTargetY >= minTargetY) {
        nextY = clamp(nextY, Math.max(0, minTargetY), Math.min(maxY, maxTargetY))
      }
    }
  }

  return {
    x: Math.round(nextX),
    y: Math.round(nextY),
    scale: Number(candidate.scale.toFixed(3)),
  }
}

function computeAutoPlacement(backgroundImage, foregroundImage, depthImage, targetObject, placementMode) {
  if (!backgroundImage || !foregroundImage || !targetObject) {
    return null
  }

  const frame = extractTargetFrame(targetObject)
  if (!frame) {
    return null
  }

  const subjectBounds = measureForegroundSubjectBounds(foregroundImage) ?? {
    x: 0,
    y: 0,
    width: foregroundImage.width,
    height: foregroundImage.height,
  }
  const subjectWidth = Math.max(1, subjectBounds.width)
  const subjectHeight = Math.max(1, subjectBounds.height)
  const subjectAspect = subjectHeight / subjectWidth
  const subjectPrior = inferForegroundPrior(subjectWidth, subjectHeight)
  const depthStats = sampleDepthStats(depthImage, targetObject.bbox)

  const perspectiveHeight = estimatePerspectiveSubjectHeight(backgroundImage, frame, subjectPrior, depthStats)
  const targetRelativeHeight = estimateTargetRelativeHeight(frame, targetObject, subjectPrior, subjectAspect)
  const baseHeight = targetRelativeHeight
    ? perspectiveHeight * 0.45 + targetRelativeHeight * 0.55
    : perspectiveHeight

  const desiredHeightByMode = {
    front: clamp(baseHeight * 1.04, 28, backgroundImage.height * 0.72),
    behind: clamp(Math.min(baseHeight * 0.9, frame.height * 0.92), 24, backgroundImage.height * 0.55),
    inside: clamp(Math.min(baseHeight * 0.78, frame.height * 0.74), 20, backgroundImage.height * 0.45),
  }
  const desiredHeight = desiredHeightByMode[placementMode] ?? desiredHeightByMode.front
  const scale = clamp(desiredHeight / subjectHeight, 0.12, 4)

  const subjectCenterOffsetX = (subjectBounds.x + subjectWidth / 2) * scale
  const subjectCenterOffsetY = (subjectBounds.y + subjectHeight / 2) * scale
  const subjectBottomOffsetY = (subjectBounds.y + subjectHeight) * scale

  const candidateByMode = {
    front: {
      x: frame.center.x - subjectCenterOffsetX,
      y: frame.foot.y + frame.height * 0.08 - subjectBottomOffsetY,
      scale,
    },
    behind: {
      x: frame.center.x - subjectCenterOffsetX,
      y: frame.foot.y - frame.height * 0.04 - subjectBottomOffsetY,
      scale,
    },
    inside: {
      x: frame.center.x - subjectCenterOffsetX,
      y: frame.center.y - subjectCenterOffsetY,
      scale,
    },
  }

  return constrainPlacementToTarget(
    candidateByMode[placementMode] ?? candidateByMode.front,
    backgroundImage,
    foregroundImage,
    targetObject,
    placementMode,
  )
}

export default function PlacementCanvas({ backgroundSrc, foregroundSrc, depthSrc, targetObject, placementMode, onChange }) {
  const canvasRef = useRef(null)
  const backgroundImageRef = useRef(null)
  const foregroundImageRef = useRef(null)
  const depthImageRef = useRef(null)
  const dragOffsetRef = useRef({ x: 0, y: 0 })
  const [placement, setPlacement] = useState({ x: 80, y: 80, scale: 1 })
  const [dragging, setDragging] = useState(false)

  useEffect(() => {
    const backgroundImage = new Image()
    const foregroundImage = new Image()
    const depthImage = new Image()
    backgroundImage.crossOrigin = 'anonymous'
    foregroundImage.crossOrigin = 'anonymous'
    depthImage.crossOrigin = 'anonymous'
    backgroundImage.src = backgroundSrc
    foregroundImage.src = foregroundSrc
    depthImage.src = depthSrc

    const updatePlacement = () => {
      const autoPlacement = computeAutoPlacement(
        backgroundImageRef.current,
        foregroundImageRef.current,
        depthImageRef.current,
        targetObject,
        placementMode,
      )
      if (autoPlacement) {
        setPlacement(autoPlacement)
      }
      draw(autoPlacement ?? placement)
    }

    backgroundImage.onload = () => {
      backgroundImageRef.current = backgroundImage
      updatePlacement()
    }
    foregroundImage.onload = () => {
      foregroundImageRef.current = foregroundImage
      updatePlacement()
    }
    depthImage.onload = () => {
      depthImageRef.current = depthImage
      updatePlacement()
    }
  }, [backgroundSrc, foregroundSrc, depthSrc, targetObject, placementMode])

  useEffect(() => {
    const autoPlacement = computeAutoPlacement(
      backgroundImageRef.current,
      foregroundImageRef.current,
      depthImageRef.current,
      targetObject,
      placementMode,
    )
    if (autoPlacement) {
      setPlacement(autoPlacement)
    }
  }, [targetObject, placementMode])

  useEffect(() => {
    onChange(placement)
    draw(placement)
  }, [onChange, placement])

  function draw(activePlacement = placement) {
    const canvas = canvasRef.current
    const backgroundImage = backgroundImageRef.current
    const foregroundImage = foregroundImageRef.current
    if (!canvas || !backgroundImage || !foregroundImage) {
      return
    }
    const context = canvas.getContext('2d')
    canvas.width = backgroundImage.width
    canvas.height = backgroundImage.height
    context.clearRect(0, 0, canvas.width, canvas.height)
    context.drawImage(backgroundImage, 0, 0)

    if (targetObject) {
      const frame = extractTargetFrame(targetObject)
      if (frame) {
        context.save()
        context.strokeStyle = '#ffe27a'
        context.fillStyle = placementMode === 'behind' ? 'rgba(255, 226, 122, 0.14)' : 'rgba(255, 226, 122, 0.08)'
        context.lineWidth = 4
        context.setLineDash([12, 8])
        if (frame.contour.length >= 3) {
          context.beginPath()
          frame.contour.forEach(([x, y], index) => {
            if (index === 0) {
              context.moveTo(x, y)
            } else {
              context.lineTo(x, y)
            }
          })
          context.closePath()
          context.fill()
          context.stroke()
        } else {
          context.fillRect(frame.x1, frame.y1, frame.width, frame.height)
          context.strokeRect(frame.x1, frame.y1, frame.width, frame.height)
        }
        context.restore()
      }
    }

    const width = foregroundImage.width * activePlacement.scale
    const height = foregroundImage.height * activePlacement.scale
    context.drawImage(foregroundImage, activePlacement.x, activePlacement.y, width, height)
    context.strokeStyle = '#ff7143'
    context.lineWidth = 3
    context.strokeRect(activePlacement.x, activePlacement.y, width, height)
  }

  function getCanvasPoint(event) {
    const canvas = canvasRef.current
    const rect = event.currentTarget.getBoundingClientRect()
    const scaleX = canvas.width / rect.width
    const scaleY = canvas.height / rect.height
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    }
  }

  function updateFromPointer(event) {
    const backgroundImage = backgroundImageRef.current
    const foregroundImage = foregroundImageRef.current
    if (!backgroundImage || !foregroundImage) {
      return
    }

    const point = getCanvasPoint(event)
    setPlacement((current) =>
      constrainPlacementToTarget(
        {
          ...current,
          x: point.x - dragOffsetRef.current.x,
          y: point.y - dragOffsetRef.current.y,
        },
        backgroundImage,
        foregroundImage,
        targetObject,
        placementMode,
      ),
    )
  }

  function handleMouseDown(event) {
    const foregroundImage = foregroundImageRef.current
    if (!foregroundImage) {
      return
    }

    const point = getCanvasPoint(event)
    const width = foregroundImage.width * placement.scale
    const height = foregroundImage.height * placement.scale
    dragOffsetRef.current = {
      x: point.x - placement.x,
      y: point.y - placement.y,
    }

    if (
      point.x < placement.x ||
      point.x > placement.x + width ||
      point.y < placement.y ||
      point.y > placement.y + height
    ) {
      dragOffsetRef.current = { x: width / 2, y: height / 2 }
    }

    setDragging(true)
    updateFromPointer(event)
  }

  return (
    <div className="placement-shell">
      <div className="placement-controls">
        <p className="helper-text">
          Auto-placement now blends target-object dimensions, real-world size priors, and local depth so the inserted subject stays closer to believable scene scale.
        </p>
      </div>
      <canvas
        className="placement-canvas"
        ref={canvasRef}
        onMouseDown={handleMouseDown}
        onMouseMove={(event) => {
          if (dragging) {
            updateFromPointer(event)
          }
        }}
        onMouseUp={() => setDragging(false)}
        onMouseLeave={() => setDragging(false)}
      />
    </div>
  )
}
